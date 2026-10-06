import time
import copy
from pathlib import Path
from PIL import Image
from shapely.geometry import Polygon, box, Point
from shapely.prepared import prep

import numpy as np
import pandas as pd
import csv
from shapely.ops import unary_union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_SCRIPTS_DIR = SCRIPT_DIR.parent
MISC_SCRIPTS_DIR = PYTHON_SCRIPTS_DIR / "5 - Miscellaneous Scripts"

if str(MISC_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(MISC_SCRIPTS_DIR))

from segmentation_common import (
    ensure_dir,
    format_seconds,
    timed_message,
    load_yaml_config,
    build_config_from_yaml,
    print_defaults_report,
    setup_logger,
    get_effective_phases_of_interest,
    get_phase_color_map,
    get_display_name,
    load_boundaries_json,
    build_outer_stitched_boundary,
    compute_canvas_from_tiles
)

CONFIG_PATH = SCRIPT_DIR / "segmentation_plotting.yaml"

TEST_PROB_FOLDER_NAME = "Prob Maps Comparisons"

PLOT_LOG_FILENAME = "make_plots.log"

sns.set_theme(style="whitegrid")

def derive_output_names(test_prob_folder_name):
    prefix = "Prob Maps"
    suffix = test_prob_folder_name[len(prefix):].strip() if test_prob_folder_name.startswith(prefix) else ""

    if suffix:
        export_folder_name = f"Particle Exports {suffix}"
        plot_folder_name = f"Plots From CSV {suffix}"
    else:
        export_folder_name = "Particle Exports"
        plot_folder_name = "Plots From CSV"

    return export_folder_name, plot_folder_name

EXPORT_FOLDER_NAME, PLOT_FOLDER_NAME = derive_output_names(TEST_PROB_FOLDER_NAME)

def get_first_image_dimensions(image_folder, pattern: str = "*.tif"):
    """
    Returns the width and height of the first image matching pattern in folder.
    """

    first_image = next(image_folder.glob(pattern))

    with Image.open(first_image) as img:
        width_of_single_image, height_of_single_image = img.size

    return width_of_single_image, height_of_single_image

def _as_bool(value):
    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "on"}

    return bool(value)

def build_tile_records_from_prob_folder(prob_folder: Path, stitching_csv: Path, cfg=None, section=None):
    """
    Builds tile_records only for tiles that exist in the probability folder.

    Supports flexible stitching CSV column names:
      - tile filename: tile_filename, filename, image_filename, file
      - tile index: tile_index, index, tile_id
      - x position: x_nom, x, x_px, x_transformed, global_x, stage_x
      - y position: y_nom, y, y_px, y_transformed, global_y, stage_y

    Excludes:
      - cfg.omit_tile_indices
      - cfg.masked_tile_indices
      - section.omit_top_tiles rules
    """

    omitted = set()
    masked = set()

    if cfg is not None:
        omitted = set(int(i) for i in getattr(cfg, "omit_tile_indices", []) or [])
        masked = set(int(i) for i in getattr(cfg, "masked_tile_indices", []) or [])

    excluded = omitted | masked

    prob_files = {}

    for p in prob_folder.glob("tile_*_prob.tif"):
        try:
            tile_index = int(p.stem.split("_")[1])
            prob_files[tile_index] = p
        except Exception:
            continue

    if not prob_files:
        raise FileNotFoundError(f"No tile_*_prob.tif files found in: {prob_folder}")

    def first_existing(row, candidates):
        for c in candidates:
            if c in row and row[c] not in [None, ""]:
                return row[c]
        return None

    def parse_tile_index(row):
        index_value = first_existing(row, ["tile_index", "index", "tile_id"])

        if index_value is not None:
            return int(float(index_value))

        filename_value = first_existing(
            row,
            ["tile_filename", "filename", "image_filename", "file"]
        )

        if filename_value is None:
            raise KeyError(
                "Could not find tile index. Expected one of "
                "'tile_index', 'index', 'tile_id', or a filename column."
            )

        stem = Path(filename_value).stem
        parts = stem.split("_")

        for part in parts:
            if part.isdigit():
                return int(part)

        raise ValueError(f"Could not parse tile index from filename: {filename_value}")

    def parse_position(row, axis):
        if axis == "x":
            candidates = ["x_nom", "x", "x_px", "x_transformed", "global_x", "stage_x"]
        else:
            candidates = ["y_nom", "y", "y_px", "y_transformed", "global_y", "stage_y"]

        value = first_existing(row, candidates)

        if value is None:
            raise KeyError(
                f"Could not find {axis}-position in stitching CSV. "
                f"Tried columns: {candidates}"
            )

        return float(value)

    tile_records = []

    with open(stitching_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            tile_index = parse_tile_index(row)

            if tile_index in excluded:
                continue

            if should_omit_tile_from_section_rules(row, tile_index, section=section):
                continue

            if tile_index not in prob_files:
                continue

            record = {
                "index": tile_index,
                "x": parse_position(row, "x"),
                "y": parse_position(row, "y"),
                "prob_path": prob_files[tile_index],
            }

            if "source_mosaic" in row:
                record["source_mosaic"] = row["source_mosaic"]

            tile_records.append(record)

    return tile_records

def tile_index_in_ranges(tile_index, ranges):
    """
    Returns True if tile_index is inside any inclusive [start, end] range.
    """

    for r in ranges or []:
        if len(r) != 2:
            continue

        start, end = int(r[0]), int(r[1])

        if start <= tile_index <= end:
            return True

    return False


def should_omit_tile_from_section_rules(row, tile_index, section=None):
    """
    Applies section-level omit_top_tiles rules.

    Expected YAML form:
      omit_top_tiles:
        - source_mosaic: "..."
          tile_indices: [...]
          tile_index_ranges:
            - [start, end]
    """

    if section is None:
        return False

    omit_rules = section.get("omit_top_tiles", []) or []

    if not omit_rules:
        return False

    row_source = None
    for key in ["source_mosaic", "mosaic", "source", "source_name"]:
        if key in row:
            row_source = str(row[key])
            break

    for rule in omit_rules:
        rule_source = rule.get("source_mosaic", None)

        if rule_source is not None:
            if row_source is None:
                continue

            if str(rule_source) != row_source:
                continue

        tile_indices = set(int(i) for i in rule.get("tile_indices", []) or [])
        tile_ranges = rule.get("tile_index_ranges", []) or []

        if tile_index in tile_indices:
            return True

        if tile_index_in_ranges(tile_index, tile_ranges):
            return True

    return False

def get_shared_axis_limits(raw_cfg):
    analysis_cfg = raw_cfg.get("analysis", {}) or {}
    return analysis_cfg.get("shared_axis_limits", {}) or {}

def get_axis_spec(shared_axis_limits, key, auto_scale=False):
    """
    Reads an axis spec from YAML.

    Expected format:
      key: [min, max, tick_spacing]

    Returns:
      (ylim, ticks)

    If auto_scale=True or missing/invalid:
      (None, None)
    """

    if auto_scale:
        return None, None

    value = shared_axis_limits.get(key, None)

    if value is None or len(value) < 2:
        return None, None

    ymin = float(value[0])
    ymax = float(value[1])

    if ymax <= ymin:
        return None, None

    ylim = (ymin, ymax)

    ticks = None

    if len(value) >= 3:
        step = float(value[2])

        if step > 0:
            ticks = np.arange(ymin, ymax + 0.5 * step, step)

    return ylim, ticks

def get_limit(shared_axis_limits, key, phase=None, auto_scale=False):
    """
    Reads shared axis limits from YAML.

    Supports:
      key:
        Phase: [low, high]
        all: [low, high]
        default: [low, high]

    If auto_scale=True, manual limits are ignored.
    """

    if auto_scale:
        return None

    block = shared_axis_limits.get(key, None)

    if block is None:
        return None

    if isinstance(block, dict):
        value = None

        if phase is not None and phase in block:
            value = block[phase]
        elif "all" in block:
            value = block["all"]
        elif "default" in block:
            value = block["default"]

    else:
        value = block

    if value is None:
        return None

    return tuple(value)

def get_plot_runtime_options(raw_cfg):
    """
    Runtime plotting options.

    Manual limits are used unless the corresponding auto-scale flag is true.
    auto_scale_all_axes overrides all manual histogram/heatmap limits.
    """

    analysis_cfg = raw_cfg.get("analysis", {}) or {}

    opts = raw_cfg.get("plot_runtime_options", None)
    if opts is None:
        opts = analysis_cfg.get("plot_runtime_options", {}) or {}
    else:
        opts = opts or {}

    master_auto_scale = _as_bool(
        opts.get(
            "auto_scale_all_y_limits",
            opts.get("auto_scale_build_height_y_limits", False)
        )
    )

    return {
        "auto_scale_build_height_density_ylim": _as_bool(
            opts.get("auto_scale_build_height_density_ylim", master_auto_scale)
        ),
        "auto_scale_build_height_size_ylim": _as_bool(
            opts.get("auto_scale_build_height_size_ylim", master_auto_scale)
        ),
        "auto_scale_build_height_aspect_ratio_ylim": _as_bool(
            opts.get("auto_scale_build_height_aspect_ratio_ylim", master_auto_scale)
        ),
        "auto_scale_horizontal_density_ylim": _as_bool(
            opts.get("auto_scale_horizontal_density_ylim", master_auto_scale)
        ),
        "auto_scale_horizontal_size_ylim": _as_bool(
            opts.get("auto_scale_horizontal_size_ylim", master_auto_scale)
        ),
        "auto_scale_horizontal_aspect_ratio_ylim": _as_bool(
            opts.get("auto_scale_horizontal_aspect_ratio_ylim", master_auto_scale)
        ),
        "auto_scale_all_axes": _as_bool(
            opts.get("auto_scale_all_axes", master_auto_scale)
        ),
        "auto_scale_area_fraction_broken_bar_axes": _as_bool(
            opts.get("auto_scale_area_fraction_broken_bar_axes", True)
        ),
    }

def _phase_rgb01(phase_color_map, phase):
    return np.array(phase_color_map[phase]) / 255.0

def save_pie_confidence(confident_pixels, uncertain_pixels, outpath):
    values = [confident_pixels, uncertain_pixels]
    labels = ["Confident", "Unconfident"]
    colors = ["tab:green", "tab:red"]

    plt.figure(figsize=(6, 6))
    plt.pie(values, labels=labels, autopct="%1.1f%%", colors=colors, startangle=90)
    plt.title("Confident vs Unconfident Pixels")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def get_area_fraction_map_from_summary_row(summary_row, effective_phases):
    """
    Reads phase area fractions directly from a summary row.

    Expected columns:
      <phase>_area_fraction

    Missing or invalid values become 0.0 so the stacked bar does not break.
    """

    phase_fraction_map = {}

    for phase in effective_phases:
        value = summary_row.get(f"{phase}_area_fraction", 0.0)

        try:
            value = float(value)
        except Exception:
            value = 0.0

        if not np.isfinite(value):
            value = 0.0

        phase_fraction_map[phase] = value

    return phase_fraction_map

def save_area_fraction_stacked_broken(
    phase_area_fraction_map,
    outpath,
    phase_color_map,
    cfg,
    top_ylim=None,
    top_yticks=None,
    bottom_ylim=None,
    bottom_yticks=None,
    title="Stacked Area Fractions (Broken Y-Axis)"
):
    phase_names = list(phase_area_fraction_map.keys())
    phase_pcts = [100.0 * float(phase_area_fraction_map[p]) for p in phase_names]
    used_pct = sum(phase_pcts)
    other_pct = max(0.0, 100.0 - used_pct)

    top_visible = max(used_pct, 1.0)
    upper_ylim = top_visible * 1.15
    auto_top_ylim = (max(0.0, 100.0 - upper_ylim), 100.0)
    auto_bottom_ylim = (0.0, min(max(other_pct * 0.15, 1.0), 15.0))

    if top_ylim is None:
        top_ylim = auto_top_ylim

    if bottom_ylim is None:
        bottom_ylim = auto_bottom_ylim

    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1,
        sharex=True,
        figsize=(7, 6),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05}
    )

    x = [0]
    width = 0.6

    for ax in [ax_top, ax_bottom]:
        running = 0.0

        ax.bar(
            x, [other_pct], width=width,
            color="lightgray", edgecolor="black", linewidth=1.0, label="Other"
        )
        running += other_pct

        for phase, pct in zip(phase_names, phase_pcts):
            ax.bar(
                x, [pct], width=width, bottom=[running],
                color=_phase_rgb01(phase_color_map, phase),
                edgecolor="black", linewidth=1.0,
                label=get_display_name(cfg, phase)
            )
            running += pct

    ax_top.set_ylim(top_ylim)
    ax_bottom.set_ylim(bottom_ylim)

    if top_yticks is not None:
        ax_top.set_yticks(top_yticks)

    if bottom_yticks is not None:
        ax_bottom.set_yticks(bottom_yticks)

    ax_top.spines["bottom"].set_visible(False)
    ax_bottom.spines["top"].set_visible(False)
    ax_top.tick_params(labeltop=False)
    ax_bottom.xaxis.tick_bottom()

    d = 0.5
    kwargs = dict(
        marker=[(-1, -d), (1, d)],
        markersize=8,
        linestyle="none",
        color="k",
        mec="k",
        mew=1,
        clip_on=False,
    )
    ax_top.plot([0, 1], [0, 0], transform=ax_top.transAxes, **kwargs)
    ax_bottom.plot([0, 1], [1, 1], transform=ax_bottom.transAxes, **kwargs)

    ax_bottom.set_xticks([0])
    ax_bottom.set_xticklabels(["Sample Area"])
    ax_top.set_ylabel("Area Fraction (%)")
    ax_top.set_title(title)

    handles = []
    labels = []

    for phase in phase_names:
        handles.append(
            plt.Rectangle(
                (0, 0), 1, 1,
                facecolor=_phase_rgb01(phase_color_map, phase),
                edgecolor="black"
            )
        )
        labels.append(get_display_name(cfg, phase))

    handles.append(
        plt.Rectangle((0, 0), 1, 1, facecolor="lightgray", edgecolor="black")
    )
    labels.append("Other")

    ax_top.legend(handles, labels, loc="best")

    fig.subplots_adjust(left=0.12, right=0.95, top=0.90, bottom=0.12, hspace=0.05)
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_single_boxplot(data, class_label, outpath, ylabel, title, color=None, ylim=None, auto_percentile=99):
    plt.figure(figsize=(5, 6))
    ax = sns.boxplot(
        y=data,
        color=(np.array(color) / 255.0) if color is not None else None,
        showfliers=False,
        width=0.4
    )
    ax.set_xticks([0])
    ax.set_xticklabels([class_label])
    plt.ylabel(ylabel)
    plt.title(title)

    if len(data) > 0:
        if ylim is not None:
            plt.ylim(ylim)
        else:
            upper = np.percentile(data, auto_percentile)
            if upper <= 0:
                upper = max(data) if len(data) > 0 else 1.0
            lower = 0.0 if np.min(data) >= 0 else np.min(data) * 1.05
            plt.ylim(lower, upper * 1.05)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_combined_boxplot(phase_data_map, outpath, ylabel, title, phase_color_map, cfg, ylim=None, auto_percentile=99):
    rows = []
    palette = {}

    for phase, vals in phase_data_map.items():
        if len(vals) > 0:
            disp = get_display_name(cfg, phase)
            palette[disp] = _phase_rgb01(phase_color_map, phase)
            for v in vals:
                rows.append({"phase": disp, "value": v})

    plt.figure(figsize=(max(6, 1.5 * max(2, len(palette))), 6))

    if len(rows) == 0:
        plt.text(0.5, 0.5, "No data", ha="center", va="center")
        plt.title(title)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(outpath, dpi=200)
        plt.close()
        return

    plot_df = pd.DataFrame(rows)
    sns.boxplot(data=plot_df, x="phase", y="value", hue="phase", palette=palette, showfliers=False, legend=False)

    plt.ylabel(ylabel)
    plt.xlabel("")
    plt.title(title)

    all_data = plot_df["value"].to_numpy()
    if len(all_data) > 0:
        if ylim is not None:
            plt.ylim(ylim)
        else:
            upper = np.percentile(all_data, auto_percentile)
            if upper <= 0:
                upper = max(all_data) if len(all_data) > 0 else 1.0
            lower = 0.0 if np.min(all_data) >= 0 else np.min(all_data) * 1.05
            plt.ylim(lower, upper * 1.05)

    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_combined_boxplot_fullrange(phase_data_map, outpath, ylabel, title, phase_color_map, cfg):
    rows = []
    palette = {}

    for phase, vals in phase_data_map.items():
        if len(vals) > 0:
            disp = get_display_name(cfg, phase)
            palette[disp] = _phase_rgb01(phase_color_map, phase)
            for v in vals:
                rows.append({"phase": disp, "value": v})

    plt.figure(figsize=(max(6, 1.5 * max(2, len(palette))), 6))

    if len(rows) == 0:
        plt.text(0.5, 0.5, "No data", ha="center", va="center")
        plt.title(title)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(outpath, dpi=200)
        plt.close()
        return

    plot_df = pd.DataFrame(rows)
    sns.boxplot(data=plot_df, x="phase", y="value", hue="phase", palette=palette, showfliers=False, legend=False)

    plt.ylabel(ylabel)
    plt.xlabel("")
    plt.title(title)

    all_data = plot_df["value"].to_numpy()
    ymin = np.min(all_data)
    ymax = np.max(all_data)

    if ymin == ymax:
        pad = max(1e-6, abs(ymax) * 0.05, 0.1)
    else:
        pad = (ymax - ymin) * 0.05

    lower = ymin - pad if ymin < 0 else max(0, ymin - pad)
    upper = ymax + pad
    plt.ylim(lower, upper)

    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_histogram(data, class_label, outpath, color, xlabel, title,
                   log_y=False, bins=30, xlim=None, ylim=None):
    plt.figure(figsize=(6, 5))
    sns.histplot(
        data,
        bins=bins,
        color=np.array(color) / 255.0,
        edgecolor="black",
        alpha=0.8,
        stat="percent"
    )
    plt.xlabel(xlabel)
    plt.ylabel("Particles (%)")
    plt.title(title)

    if xlim is not None:
        plt.xlim(xlim)

    if log_y:
        plt.yscale("log")

    if ylim is not None:
        plt.ylim(ylim)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_overlay_histogram(phase_data_map, outpath, xlabel, title, phase_color_map,
                           cfg, bins=30, log_y=False, xlim=None, ylim=None):
    plt.figure(figsize=(6, 5))
    plotted_any = False

    for phase, vals in phase_data_map.items():
        if len(vals) > 0:
            sns.histplot(
                vals,
                bins=bins,
                color=_phase_rgb01(phase_color_map, phase),
                alpha=0.35,
                edgecolor="black",
                stat="percent",
                label=get_display_name(cfg, phase)
            )
            plotted_any = True

    plt.xlabel(xlabel)
    plt.ylabel("Particles (%)")
    plt.title(title)

    if plotted_any:
        plt.legend()

    if xlim is not None:
        plt.xlim(xlim)

    if log_y:
        plt.yscale("log")

    if ylim is not None:
        plt.ylim(ylim)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def build_sample_polygon_from_boundaries(boundaries, buffer_px=0):
    """
    Builds a Shapely polygon/multipolygon from sample boundaries.

    Exteriors define valid sample regions.
    Interiors define holes/excluded/masked regions.

    boundary coordinates are assumed to be in stitched pixel coordinates.
    """

    def make_valid_polygon(coords):
        if coords is None or len(coords) < 3:
            return None

        poly = Polygon(coords)

        if not poly.is_valid:
            poly = poly.buffer(0)

        if poly.is_empty or poly.area <= 0:
            return None

        return poly

    exteriors = boundaries.get("exteriors", [])
    interiors = boundaries.get("interiors", [])

    exterior_polys = []

    for exterior in exteriors:
        poly = make_valid_polygon(exterior)
        if poly is not None:
            exterior_polys.append(poly)

    if not exterior_polys:
        raise ValueError("No valid exterior polygons found.")

    sample_poly = unary_union(exterior_polys)

    interior_polys = []

    for interior in interiors:
        hole_poly = make_valid_polygon(interior)
        if hole_poly is not None:
            interior_polys.append(hole_poly)

    if interior_polys:
        sample_poly = sample_poly.difference(unary_union(interior_polys))

    if buffer_px != 0:
        sample_poly = sample_poly.buffer(buffer_px)

    if sample_poly.is_empty:
        raise ValueError("Sample polygon is empty after building boundaries.")

    return sample_poly

def filter_particles_to_sample_boundary(particles_df, boundaries, buffer_px=0):
    """
    Keeps only particles whose centroids are inside the valid sample polygon.

    Valid sample polygon = exteriors - interiors.

    Uses centroid_col and centroid_row in stitched pixel coordinates.
    """

    if particles_df.empty:
        return particles_df.copy()

    required_cols = {"centroid_col", "centroid_row"}

    missing = required_cols - set(particles_df.columns)
    if missing:
        raise KeyError(f"Missing required particle centroid columns: {missing}")

    sample_poly = build_sample_polygon_from_boundaries(
        boundaries=boundaries,
        buffer_px=buffer_px
    )

    prepared_poly = prep(sample_poly)

    x = particles_df["centroid_col"].to_numpy()
    y = particles_df["centroid_row"].to_numpy()

    keep = np.array(
        [
            prepared_poly.covers(Point(float(xi), float(yi)))
            for xi, yi in zip(x, y)
        ],
        dtype=bool
    )

    return particles_df.loc[keep].copy()

def make_corrected_summary_from_filtered_particles(
    original_summary_row,
    particles_df,
    boundaries,
    effective_phases,
    pixel_size_um
):
    """
    Creates a corrected summary row using filtered particles and actual sample area.

    Updates:
      - sample_pixels
      - sample_area_um2
      - per-phase area fraction
      - per-phase number density

    Leaves other original summary values unchanged.
    """

    corrected = dict(original_summary_row)

    sample_poly = build_sample_polygon_from_boundaries(
        boundaries=boundaries,
        buffer_px=0
    )

    sample_area_px = sample_poly.area
    sample_area_um2 = sample_area_px * pixel_size_um**2

    corrected["sample_pixels"] = sample_area_px
    corrected["sample_area_um2"] = sample_area_um2

    for phase in effective_phases:
        phase_df = particles_df[particles_df["class_name"] == phase]

        if phase_df.empty:
            phase_area_px = 0.0
            phase_count = 0
        else:
            phase_count = len(phase_df)

            if "area_px" in phase_df.columns:
                phase_area_px = phase_df["area_px"].sum()
            elif "area_um2" in phase_df.columns:
                phase_area_px = phase_df["area_um2"].sum() / pixel_size_um**2
            else:
                raise KeyError("Expected either 'area_px' or 'area_um2' in particles_df.")

        if sample_area_px > 0:
            corrected[f"{phase}_area_fraction"] = phase_area_px / sample_area_px
        else:
            corrected[f"{phase}_area_fraction"] = np.nan

        if sample_area_um2 > 0:
            corrected[f"{phase}_number_density_per_um2"] = phase_count / sample_area_um2
        else:
            corrected[f"{phase}_number_density_per_um2"] = np.nan

    return corrected

def compute_boundary_bin_areas(boundaries, bin_size_um, um_per_pixel):
    """
    Computes actual sample area inside each Y-bin and X-bin.

    Uses exterior boundaries as sample area and subtracts interior boundaries
    as holes/excluded regions.

    Assumes boundary points are [x, y] in stitched pixel coordinates.
    """

    if bin_size_um <= 0:
        raise ValueError(f"bin_size_um must be > 0, got {bin_size_um}")

    if um_per_pixel <= 0:
        raise ValueError(f"um_per_pixel must be > 0, got {um_per_pixel}")

    bin_size_px = bin_size_um / um_per_pixel

    sample_poly = build_sample_polygon_from_boundaries(
        boundaries=boundaries,
        buffer_px=0
    )

    xmin, ymin, xmax, ymax = sample_poly.bounds

    horizontal_bins = []
    y0 = ymin
    bin_id = 0

    while y0 < ymax:
        y1 = min(y0 + bin_size_px, ymax)
        bin_rect = box(xmin, y0, xmax, y1)

        area_px2 = sample_poly.intersection(bin_rect).area

        horizontal_bins.append({
            "bin_id": bin_id,
            "y_min_px": y0,
            "y_max_px": y1,
            "y_center_px": 0.5 * (y0 + y1),
            "y_min_um": y0 * um_per_pixel,
            "y_max_um": y1 * um_per_pixel,
            "y_center_um": 0.5 * (y0 + y1) * um_per_pixel,
            "area_px2": area_px2,
            "area_um2": area_px2 * um_per_pixel**2,
        })

        y0 = y1
        bin_id += 1

    vertical_bins = []
    x0 = xmin
    bin_id = 0

    while x0 < xmax:
        x1 = min(x0 + bin_size_px, xmax)
        bin_rect = box(x0, ymin, x1, ymax)

        area_px2 = sample_poly.intersection(bin_rect).area

        vertical_bins.append({
            "bin_id": bin_id,
            "x_min_px": x0,
            "x_max_px": x1,
            "x_center_px": 0.5 * (x0 + x1),
            "x_min_um": x0 * um_per_pixel,
            "x_max_um": x1 * um_per_pixel,
            "x_center_um": 0.5 * (x0 + x1) * um_per_pixel,
            "area_px2": area_px2,
            "area_um2": area_px2 * um_per_pixel**2,
        })

        x0 = x1
        bin_id += 1

    return {
        "horizontal": pd.DataFrame(horizontal_bins),
        "vertical": pd.DataFrame(vertical_bins),
    }

def compute_density_grid_cell_areas_um2(boundaries, x_edges_um, y_edges_um, pixel_size_um):
    """
    Computes the actual valid sample area inside each 2D heatmap grid cell.

    Cells fully outside the sample boundary get np.nan.
    Cells partially inside the sample get their true intersected area.

    Returns:
        cell_area_um2 with shape (ny, nx)
    """

    sample_poly = build_sample_polygon_from_boundaries(
        boundaries=boundaries,
        buffer_px=0
    )

    x_edges_px = np.asarray(x_edges_um, dtype=float) / pixel_size_um
    y_edges_px = np.asarray(y_edges_um, dtype=float) / pixel_size_um

    nx = len(x_edges_px) - 1
    ny = len(y_edges_px) - 1

    cell_area_um2 = np.full((ny, nx), np.nan, dtype=float)

    for iy in range(ny):
        y0 = y_edges_px[iy]
        y1 = y_edges_px[iy + 1]

        for ix in range(nx):
            x0 = x_edges_px[ix]
            x1 = x_edges_px[ix + 1]

            cell = box(x0, y0, x1, y1)
            valid_area_px2 = sample_poly.intersection(cell).area

            if valid_area_px2 > 0:
                cell_area_um2[iy, ix] = valid_area_px2 * pixel_size_um**2

    return cell_area_um2

def plot_hard_seams(pixel_size_um, seam_y_px=None, seam_labels=None):
    if not seam_y_px:
        return

    if seam_labels is None:
        seam_labels = [None] * len(seam_y_px)

    ax = plt.gca()

    for i, y_px in enumerate(seam_y_px):
        y_um = float(y_px) * pixel_size_um

        ax.axhline(
            y=y_um,
            color="cyan",
            linestyle=":",
            linewidth=1.8,
            alpha=0.9
        )

        label = seam_labels[i] if i < len(seam_labels) else None
        if label:
            ax.text(
                0.01,
                y_um,
                label,
                color="cyan",
                fontsize=8,
                va="bottom",
                ha="left",
                transform=ax.get_yaxis_transform()
            )

def plot_sample_boundaries(pixel_size_um, all_sample_boundaries=None, included_sample_boundaries=None):
    if all_sample_boundaries is not None:
        for boundary_xy in all_sample_boundaries.get("exteriors", []):
            if boundary_xy is None or len(boundary_xy) == 0:
                continue
            x_um = boundary_xy[:, 0] * pixel_size_um
            y_um = boundary_xy[:, 1] * pixel_size_um
            plt.plot(x_um, y_um, color="red", linewidth=1.2, linestyle=":", alpha=0.9)

        for boundary_xy in all_sample_boundaries.get("interiors", []):
            if boundary_xy is None or len(boundary_xy) == 0:
                continue
            x_um = boundary_xy[:, 0] * pixel_size_um
            y_um = boundary_xy[:, 1] * pixel_size_um
            plt.plot(x_um, y_um, color="red", linewidth=1.2, linestyle=":", alpha=0.9)

    if included_sample_boundaries is not None:
        for boundary_xy in included_sample_boundaries.get("exteriors", []):
            if boundary_xy is None or len(boundary_xy) == 0:
                continue
            x_um = boundary_xy[:, 0] * pixel_size_um
            y_um = boundary_xy[:, 1] * pixel_size_um
            plt.plot(x_um, y_um, color="red", linewidth=1.2, linestyle="-", alpha=0.9)

        for boundary_xy in included_sample_boundaries.get("interiors", []):
            if boundary_xy is None or len(boundary_xy) == 0:
                continue
            x_um = boundary_xy[:, 0] * pixel_size_um
            y_um = boundary_xy[:, 1] * pixel_size_um
            plt.plot(x_um, y_um, color="red", linewidth=1.2, linestyle="-", alpha=0.9)

def save_centroid_scatter(df, class_name, outpath, pixel_size_um, color, cfg,
                          all_sample_boundaries=None,
                          included_sample_boundaries=None):
    class_df = df[df["class_name"] == class_name].copy()

    plt.figure(figsize=(8, 6))

    plot_sample_boundaries(
        pixel_size_um=pixel_size_um,
        all_sample_boundaries=all_sample_boundaries,
        included_sample_boundaries=included_sample_boundaries
    )

    if class_df.empty:
        plt.text(0.5, 0.5, f"No {get_display_name(cfg, class_name)} particles", ha="center", va="center")
        plt.title(f"{get_display_name(cfg, class_name)} Particle Centroids")
        plt.xlabel(r"Centroid X ($\mu m$)")
        plt.ylabel(r"Build Height / Y ($\mu m$)")
        plt.tight_layout()
        plt.savefig(outpath, dpi=200)
        plt.close()
        return

    x_um = class_df["centroid_col"].to_numpy() * pixel_size_um
    y_um = class_df["centroid_row"].to_numpy() * pixel_size_um

    plt.scatter(x_um, y_um, s=8, alpha=0.35, color=np.array(color) / 255.0)

    plt.xlabel(r"Centroid X ($\mu m$)")
    plt.ylabel(r"Build Height / Y ($\mu m$)")
    plt.title(f"{get_display_name(cfg, class_name)} Particle Centroids")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_size_spatial_plot(df, class_name, outpath, pixel_size_um, value_col, value_label, title,
                           all_sample_boundaries=None,
                           included_sample_boundaries=None):
    class_df = df[df["class_name"] == class_name].copy()

    plt.figure(figsize=(8, 6))

    plot_sample_boundaries(
        pixel_size_um=pixel_size_um,
        all_sample_boundaries=all_sample_boundaries,
        included_sample_boundaries=included_sample_boundaries
    )

    valid = class_df[np.isfinite(class_df[value_col])].copy()

    if valid.empty:
        plt.text(0.5, 0.5, f"No valid {class_name} particles", ha="center", va="center")
        plt.title(title)
        plt.xlabel(r"Centroid X ($\mu m$)")
        plt.ylabel(r"Build Height / Y ($\mu m$)")
        plt.gca().set_aspect("equal", adjustable="box")
        plt.tight_layout()
        plt.savefig(outpath, dpi=200)
        plt.close()
        return

    x_um = valid["centroid_col"].to_numpy() * pixel_size_um
    y_um = valid["centroid_row"].to_numpy() * pixel_size_um
    vals = valid[value_col].to_numpy()

    sc = plt.scatter(x_um, y_um, c=vals, cmap="plasma", s=20, alpha=0.85)
    plt.colorbar(sc, label=value_label)

    plt.xlabel(r"Centroid X ($\mu m$)")
    plt.ylabel(r"Build Height / Y ($\mu m$)")
    plt.title(title)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_number_density_bar(phase_density_map, outpath, phase_color_map, cfg):
    phases = list(phase_density_map.keys())
    labels = [get_display_name(cfg, p) for p in phases]
    values = [phase_density_map[p] for p in phases]
    colors = [_phase_rgb01(phase_color_map, p) for p in phases]

    plt.figure(figsize=(max(6, 1.3 * len(labels)), 5))
    sns.barplot(x=labels, y=values, hue=labels, palette=colors, legend=False, edgecolor="black")
    plt.ylabel(r"Number Density (particles / $\mu m^2$)")
    plt.xlabel("")
    plt.title("Global Particle Number Density")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def _compute_density_grid(df, class_name, pixel_size_um, out_w, out_h, bin_size_um, boundaries=None):
    if class_name == "all":
        class_df = df.copy()
    else:
        class_df = df[df["class_name"] == class_name].copy()

    width_um = out_w * pixel_size_um
    height_um = out_h * pixel_size_um

    nx = max(1, int(np.ceil(width_um / bin_size_um)))
    ny = max(1, int(np.ceil(height_um / bin_size_um)))

    x_edges = np.linspace(0, width_um, nx + 1)
    y_edges = np.linspace(0, height_um, ny + 1)

    if class_df.empty:
        counts = np.zeros((ny, nx), dtype=float)
    else:
        x_um = class_df["centroid_col"].to_numpy() * pixel_size_um
        y_um = class_df["centroid_row"].to_numpy() * pixel_size_um

        counts, _, _ = np.histogram2d(y_um, x_um, bins=[y_edges, x_edges])

    if boundaries is not None:
        cell_area_um2 = compute_density_grid_cell_areas_um2(
            boundaries=boundaries,
            x_edges_um=x_edges,
            y_edges_um=y_edges,
            pixel_size_um=pixel_size_um
        )

        heat = np.divide(
            counts,
            cell_area_um2,
            out=np.full_like(counts, np.nan, dtype=float),
            where=np.isfinite(cell_area_um2) & (cell_area_um2 > 0)
        )

    else:
        bin_area_um2 = (x_edges[1] - x_edges[0]) * (y_edges[1] - y_edges[0])

        if bin_area_um2 > 0:
            heat = counts / bin_area_um2
        else:
            heat = np.zeros_like(counts, dtype=float)

    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])

    return heat, x_edges, y_edges, x_centers, y_centers, width_um, height_um

def save_density_heatmap(df, class_name, outpath, pixel_size_um, out_w, out_h, bin_size_um, cfg,
                         all_sample_boundaries=None, included_sample_boundaries=None,
                         sample_boundaries=None,
                         seam_y_px=None, seam_labels=None, clim=None):
    title_name = "All" if class_name == "all" else get_display_name(cfg, class_name)

    heat_um2, _, _, _, _, width_um, height_um = _compute_density_grid(
        df=df,
        class_name=class_name,
        pixel_size_um=pixel_size_um,
        out_w=out_w,
        out_h=out_h,
        bin_size_um=bin_size_um,
        boundaries=sample_boundaries
    )

    heat_mm2 = heat_um2 * 1_000_000.0

    width_mm = width_um / 1000.0
    height_mm = height_um / 1000.0

    clim_mm2 = None
    if clim is not None:
        clim_mm2 = (clim[0] * 1_000_000.0, clim[1] * 1_000_000.0)

    plt.figure(figsize=(8, 6))
    im = plt.imshow(
        heat_mm2,
        origin="lower",
        cmap="plasma",
        extent=[0, width_mm, 0, height_mm],
        aspect="equal",
        vmin=clim_mm2[0] if clim_mm2 is not None else None,
        vmax=clim_mm2[1] if clim_mm2 is not None else None
    )

    plot_sample_boundaries(
        pixel_size_um=pixel_size_um / 1000.0,
        all_sample_boundaries=all_sample_boundaries,
        included_sample_boundaries=included_sample_boundaries
    )

    plot_hard_seams(
        pixel_size_um=pixel_size_um / 1000.0,
        seam_y_px=seam_y_px,
        seam_labels=seam_labels
    )

    plt.colorbar(im, label=r"Local Number Density (particles / mm$^2$)")
    plt.xlabel("X (mm)")
    plt.ylabel("Build Height / Y (mm)")
    plt.title(f"{title_name} Particle Number Density Heatmap")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_density_topo_plot(df, class_name, outpath, pixel_size_um, out_w, out_h, bin_size_um, cfg,
                           all_sample_boundaries=None, included_sample_boundaries=None,
                           sample_boundaries=None, levels=12):
    title_name = "All" if class_name == "all" else get_display_name(cfg, class_name)

    heat, _, _, x_centers, y_centers, _, _ = _compute_density_grid(
        df=df,
        class_name=class_name,
        pixel_size_um=pixel_size_um,
        out_w=out_w,
        out_h=out_h,
        bin_size_um=bin_size_um,
        boundaries=sample_boundaries
    )

    X, Y = np.meshgrid(x_centers, y_centers)

    plt.figure(figsize=(8, 6))

    finite_heat = heat[np.isfinite(heat)]
    vmax = float(np.max(finite_heat)) if finite_heat.size > 0 else 0.0

    if vmax <= 0:
        plt.text(
            0.5,
            0.5,
            f"No {title_name} particles",
            ha="center",
            va="center",
            transform=plt.gca().transAxes
        )
    else:
        cf = plt.contourf(X, Y, heat, levels=levels, cmap="plasma")
        plt.contour(X, Y, heat, levels=levels, colors="k", linewidths=0.4, alpha=0.5)
        plt.colorbar(cf, label=r"Local Number Density (particles / $\mu m^2$)")

    plot_sample_boundaries(
        pixel_size_um=pixel_size_um,
        all_sample_boundaries=all_sample_boundaries,
        included_sample_boundaries=included_sample_boundaries
    )

    plt.xlabel(r"X ($\mu m$)")
    plt.ylabel(r"Build Height / Y ($\mu m$)")
    plt.title(f"{title_name} Particle Number Density Filled Contour")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_cluster_fraction_bar(phase_fraction_map, threshold_um, outpath, phase_color_map, cfg):
    phases = list(phase_fraction_map.keys())
    labels = [get_display_name(cfg, p) for p in phases]
    values = [100.0 * phase_fraction_map[p] for p in phases]
    colors = [_phase_rgb01(phase_color_map, p) for p in phases]

    plt.figure(figsize=(max(6, 1.3 * len(labels)), 5))
    sns.barplot(x=labels, y=values, hue=labels, palette=colors, legend=False, edgecolor="black")
    plt.ylabel("Cluster / Agglomeration Fraction (%)")
    plt.xlabel("")
    plt.title(f"Fraction with Neighbor Within {threshold_um:.2f} μm")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_mnn_spatial_plot(df, class_name, outpath, pixel_size_um, mnn_col, cfg,
                          all_sample_boundaries=None,
                          included_sample_boundaries=None,
                          draw_connection_lines=False):
    class_df = df[df["class_name"] == class_name].copy()

    plt.figure(figsize=(8, 6))

    plot_sample_boundaries(
        pixel_size_um=pixel_size_um,
        all_sample_boundaries=all_sample_boundaries,
        included_sample_boundaries=included_sample_boundaries
    )

    valid = class_df[np.isfinite(class_df[mnn_col])].copy()

    if valid.empty:
        plt.text(0.5, 0.5, f"No valid {get_display_name(cfg, class_name)} particles", ha="center", va="center")
        plt.title(f"{get_display_name(cfg, class_name)} {mnn_col} Spatial Plot")
        plt.xlabel(r"Centroid X ($\mu m$)")
        plt.ylabel(r"Build Height / Y ($\mu m$)")
        plt.gca().set_aspect("equal", adjustable="box")
        plt.tight_layout()
        plt.savefig(outpath, dpi=200)
        plt.close()
        return

    x_um = valid["centroid_col"].to_numpy() * pixel_size_um
    y_um = valid["centroid_row"].to_numpy() * pixel_size_um
    mnn_vals = valid[mnn_col].to_numpy()

    sc = plt.scatter(x_um, y_um, c=mnn_vals, cmap="plasma", s=20, alpha=0.85)
    plt.colorbar(sc, label=r"Nearest Neighbor Distance ($\mu m$)")

    if draw_connection_lines:
        if mnn_col == "mnn_same_um":
            nn_idx_col = "mnn_same_neighbor_index"
        else:
            nn_idx_col = "mnn_all_neighbor_index"

        for idx, row in valid.iterrows():
            nn_idx = row.get(nn_idx_col, np.nan)
            if pd.isna(nn_idx):
                continue

            nn_idx = int(nn_idx)

            if nn_idx not in df.index:
                continue

            nn_row = df.loc[nn_idx]

            x1 = row["centroid_col"] * pixel_size_um
            y1 = row["centroid_row"] * pixel_size_um
            x2 = nn_row["centroid_col"] * pixel_size_um
            y2 = nn_row["centroid_row"] * pixel_size_um

            plt.plot([x1, x2], [y1, y2], color="gray", linewidth=0.5, alpha=0.4)

    title = (
        f"{get_display_name(cfg, class_name)} Same-Class MNN Spatial Plot"
        if mnn_col == "mnn_same_um"
        else f"{get_display_name(cfg, class_name)} All-Particle MNN Spatial Plot"
    )

    plt.xlabel(r"Centroid X ($\mu m$)")
    plt.ylabel(r"Build Height / Y ($\mu m$)")
    plt.title(title)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_build_height_histogram(df, class_name, outpath, pixel_size_um, color, cfg, bins=40):
    class_df = df[df["class_name"] == class_name].copy()

    plt.figure(figsize=(7, 5))

    if class_df.empty:
        plt.text(0.5, 0.5, f"No {get_display_name(cfg, class_name)} particles", ha="center", va="center")
        plt.title(f"{get_display_name(cfg, class_name)} Build Height Histogram")
        plt.xlabel(r"Build Height / Y ($\mu m$)")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(outpath, dpi=200)
        plt.close()
        return

    y_um = class_df["centroid_row"].to_numpy() * pixel_size_um

    sns.histplot(
        y_um,
        bins=bins,
        color=np.array(color) / 255.0,
        edgecolor="black",
        alpha=0.8,
        stat="percent"
    )

    plt.xlabel(r"Build Height / Y ($\mu m$)")
    plt.ylabel("Particle (%)")
    plt.title(f"{get_display_name(cfg, class_name)} Build Height Histogram")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_build_height_number_density(
    df,
    class_name,
    outpath,
    pixel_size_um,
    out_w,
    out_h,
    bin_size_um,
    color,
    cfg,
    ylim=None,
    bin_areas=None
):

    class_df = df[df["class_name"] == class_name].copy()

    if bin_areas is not None:
        bins_df = bin_areas["horizontal"]

        y_edges = np.concatenate([
            bins_df["y_min_um"].to_numpy(),
            [bins_df["y_max_um"].iloc[-1]]
        ])

        y_centers_um = bins_df["y_center_um"].to_numpy()
        bin_area_um2 = bins_df["area_um2"].to_numpy()

    else:
        width_um = out_w * pixel_size_um
        height_um = out_h * pixel_size_um

        y_edges = np.arange(0, height_um + bin_size_um, bin_size_um)
        if len(y_edges) < 2:
            y_edges = np.array([0.0, height_um if height_um > 0 else bin_size_um])

        y_centers_um = 0.5 * (y_edges[:-1] + y_edges[1:])
        bin_area_um2 = width_um * np.diff(y_edges)

    if class_df.empty:
        density_um2 = np.zeros_like(y_centers_um, dtype=float)
    else:
        y_um = class_df["centroid_row"].to_numpy() * pixel_size_um
        counts, _ = np.histogram(y_um, bins=y_edges)

        density_um2 = np.divide(
            counts,
            bin_area_um2,
            out=np.zeros_like(y_centers_um, dtype=float),
            where=bin_area_um2 > 0
        )

    # Convert to mm units for plotting
    y_centers_mm = y_centers_um / 1000.0
    density_mm2 = density_um2 * 1_000_000.0

    ylim_mm2 = None
    if ylim is not None:
        ylim_mm2 = (ylim[0] * 1_000_000.0, ylim[1] * 1_000_000.0)

    plt.figure(figsize=(7, 5))
    plt.plot(y_centers_mm, density_mm2, color=np.array(color) / 255.0, linewidth=2)
    plt.fill_between(y_centers_mm, density_mm2, color=np.array(color) / 255.0, alpha=0.25)

    plt.xlabel("Build Height / Y (mm)")
    plt.ylabel(r"Number Density (particles / mm$^2$)")
    plt.title(f"{get_display_name(cfg, class_name)} Number Density vs Build Height")

    if ylim_mm2 is not None:
        plt.ylim(ylim_mm2)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def safe_filename_part(text):
    """
    Makes phase names safe for CSV filenames.
    """

    return (
        str(text)
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )


def export_build_height_density_csv(
    df,
    class_name,
    outpath,
    pixel_size_um,
    out_w,
    out_h,
    bin_size_um,
    bin_areas=None
):
    """
    Exports the underlying data for build-height number density plots.

    Main plotting columns:
      x = bin_center_mm
      y = density_per_mm2
    """

    class_df = df[df["class_name"] == class_name].copy()

    if bin_areas is not None:
        bins_df = bin_areas["horizontal"]

        y_min_um = bins_df["y_min_um"].to_numpy()
        y_max_um = bins_df["y_max_um"].to_numpy()
        y_edges = np.concatenate([y_min_um, [y_max_um[-1]]])
        y_center_um = bins_df["y_center_um"].to_numpy()
        area_um2 = bins_df["area_um2"].to_numpy()

    else:
        width_um = out_w * pixel_size_um
        height_um = out_h * pixel_size_um

        y_edges = np.arange(0, height_um + bin_size_um, bin_size_um)

        if len(y_edges) < 2:
            y_edges = np.array([0.0, height_um if height_um > 0 else bin_size_um])

        y_min_um = y_edges[:-1]
        y_max_um = y_edges[1:]
        y_center_um = 0.5 * (y_min_um + y_max_um)
        area_um2 = width_um * np.diff(y_edges)

    if class_df.empty:
        counts = np.zeros_like(y_center_um, dtype=int)
    else:
        y_um = class_df["centroid_row"].to_numpy() * pixel_size_um
        counts, _ = np.histogram(y_um, bins=y_edges)

    density_per_um2 = np.divide(
        counts,
        area_um2,
        out=np.zeros_like(y_center_um, dtype=float),
        where=area_um2 > 0
    )

    out_df = pd.DataFrame({
        "class_name": class_name,
        "bin_id": np.arange(len(y_center_um)),
        "bin_min_um": y_min_um,
        "bin_max_um": y_max_um,
        "bin_center_um": y_center_um,
        "bin_center_mm": y_center_um / 1000.0,
        "count": counts,
        "area_um2": area_um2,
        "density_per_um2": density_per_um2,
        "density_per_mm2": density_per_um2 * 1_000_000.0,
    })

    out_df.to_csv(outpath, index=False)


def export_build_height_binned_stats_csv(
    df,
    class_name,
    outpath,
    pixel_size_um,
    out_h,
    bin_size_um,
    value_col
):
    """
    Exports the underlying data for build-height mean/median plots.

    Main plotting columns:
      x = bin_center_mm
      y = median

    Optional overlay:
      y = mean
    """

    class_df = df[df["class_name"] == class_name].copy()

    height_um = out_h * pixel_size_um
    y_edges = np.arange(0, height_um + bin_size_um, bin_size_um)

    if len(y_edges) < 2:
        y_edges = np.array([0.0, height_um if height_um > 0 else bin_size_um])

    y_min_um = y_edges[:-1]
    y_max_um = y_edges[1:]
    y_center_um = 0.5 * (y_min_um + y_max_um)

    rows = []

    if class_df.empty or value_col not in class_df.columns:
        for i in range(len(y_center_um)):
            rows.append({
                "class_name": class_name,
                "value_col": value_col,
                "bin_id": i,
                "bin_min_um": y_min_um[i],
                "bin_max_um": y_max_um[i],
                "bin_center_um": y_center_um[i],
                "bin_center_mm": y_center_um[i] / 1000.0,
                "count": 0,
                "mean": np.nan,
                "median": np.nan,
                "std": np.nan,
                "q25": np.nan,
                "q75": np.nan,
            })

    else:
        y_um = class_df["centroid_row"].to_numpy() * pixel_size_um
        vals = class_df[value_col].to_numpy()

        bin_idx = np.digitize(y_um, y_edges) - 1

        for i in range(len(y_center_um)):
            in_bin = (
                (bin_idx == i)
                & np.isfinite(vals)
            )

            bin_vals = vals[in_bin]

            if len(bin_vals) > 0:
                mean_val = np.mean(bin_vals)
                median_val = np.median(bin_vals)
                std_val = np.std(bin_vals)
                q25_val = np.percentile(bin_vals, 25)
                q75_val = np.percentile(bin_vals, 75)
            else:
                mean_val = np.nan
                median_val = np.nan
                std_val = np.nan
                q25_val = np.nan
                q75_val = np.nan

            rows.append({
                "class_name": class_name,
                "value_col": value_col,
                "bin_id": i,
                "bin_min_um": y_min_um[i],
                "bin_max_um": y_max_um[i],
                "bin_center_um": y_center_um[i],
                "bin_center_mm": y_center_um[i] / 1000.0,
                "count": len(bin_vals),
                "mean": mean_val,
                "median": median_val,
                "std": std_val,
                "q25": q25_val,
                "q75": q75_val,
            })

    pd.DataFrame(rows).to_csv(outpath, index=False)

def save_build_height_binned_mean_median_line(
    df,
    class_name,
    outpath,
    pixel_size_um,
    out_h,
    bin_size_um,
    value_col,
    ylabel,
    title,
    color,
    cfg,
    ylim=None
):
    class_df = df[df["class_name"] == class_name].copy()
    height_um = out_h * pixel_size_um

    y_edges = np.arange(0, height_um + bin_size_um, bin_size_um)
    if len(y_edges) < 2:
        y_edges = np.array([0.0, height_um if height_um > 0 else bin_size_um])

    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])

    mean_vals = np.full_like(y_centers, np.nan, dtype=float)
    median_vals = np.full_like(y_centers, np.nan, dtype=float)

    if not class_df.empty and value_col in class_df.columns:
        y_um = class_df["centroid_row"].to_numpy() * pixel_size_um
        vals = class_df[value_col].to_numpy()

        bin_idx = np.digitize(y_um, y_edges) - 1
        valid = (
            (bin_idx >= 0)
            & (bin_idx < len(y_centers))
            & np.isfinite(vals)
        )

        for i in range(len(y_centers)):
            bin_vals = vals[valid & (bin_idx == i)]
            if len(bin_vals) > 0:
                mean_vals[i] = np.mean(bin_vals)
                median_vals[i] = np.median(bin_vals)

    phase_color = np.array(color) / 255.0

    plt.figure(figsize=(7, 5))

    # Median is solid because it is the more robust typical trend
    plt.plot(
        y_centers,
        median_vals,
        color=phase_color,
        linewidth=2,
        linestyle="-",
        label="Median"
    )

    plt.fill_between(
        y_centers,
        median_vals,
        color=phase_color,
        alpha=0.25
    )

    # Mean is dotted because it is more sensitive to large outliers
    plt.plot(
        y_centers,
        mean_vals,
        color=phase_color,
        linewidth=2,
        linestyle=":",
        label="Mean"
    )

    plt.xlabel(r"Build Height / Y ($\mu m$)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()

    if ylim is not None:
        plt.ylim(ylim)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_build_height_area_fraction(
    df,
    class_name,
    outpath,
    pixel_size_um,
    out_w,
    out_h,
    bin_size_um,
    color,
    cfg,
    ylim=None,
    bin_areas=None
):

    class_df = df[df["class_name"] == class_name].copy()

    if bin_areas is not None:
        bins_df = bin_areas["horizontal"]

        y_edges = np.concatenate([
            bins_df["y_min_um"].to_numpy(),
            [bins_df["y_max_um"].iloc[-1]]
        ])

        y_centers = bins_df["y_center_um"].to_numpy()
        stripe_area_um2 = bins_df["area_um2"].to_numpy()

    else:
        width_um = out_w * pixel_size_um
        height_um = out_h * pixel_size_um

        y_edges = np.arange(0, height_um + bin_size_um, bin_size_um)
        if len(y_edges) < 2:
            y_edges = np.array([0.0, height_um if height_um > 0 else bin_size_um])

        y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
        stripe_area_um2 = width_um * np.diff(y_edges)

    if class_df.empty:
        area_fraction = np.zeros_like(y_centers, dtype=float)
    else:
        y_um = class_df["centroid_row"].to_numpy() * pixel_size_um
        area_um2 = class_df["area_px"].to_numpy() * pixel_size_um * pixel_size_um

        area_sum, _ = np.histogram(y_um, bins=y_edges, weights=area_um2)

        area_fraction = np.divide(
            area_sum,
            stripe_area_um2,
            out=np.zeros_like(y_centers, dtype=float),
            where=stripe_area_um2 > 0
        )

    plt.figure(figsize=(7, 5))
    plt.plot(y_centers, area_fraction, color=np.array(color) / 255.0, linewidth=2)
    plt.fill_between(y_centers, area_fraction, color=np.array(color) / 255.0, alpha=0.25)

    plt.xlabel(r"Build Height / Y ($\mu m$)")
    plt.ylabel("Area Fraction")
    plt.title(f"{get_display_name(cfg, class_name)} Area Fraction vs Build Height")

    if ylim is not None:
        plt.ylim(ylim)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_horizontal_position_histogram(df, class_name, outpath, pixel_size_um, color, cfg, bins=40):
    class_df = df[df["class_name"] == class_name].copy()

    plt.figure(figsize=(7, 5))

    if class_df.empty:
        plt.text(0.5, 0.5, f"No {get_display_name(cfg, class_name)} particles", ha="center", va="center")
        plt.title(f"{get_display_name(cfg, class_name)} Horizontal Position Histogram")
        plt.xlabel(r"Horizontal Position / X ($\mu m$)")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(outpath, dpi=200)
        plt.close()
        return

    x_um = class_df["centroid_col"].to_numpy() * pixel_size_um

    sns.histplot(
        x_um,
        bins=bins,
        color=np.array(color) / 255.0,
        edgecolor="black",
        alpha=0.8,
        stat="percent"
    )

    plt.xlabel(r"Horizontal Position / X ($\mu m$)")
    plt.ylabel("Particles (%)")
    plt.title(f"{get_display_name(cfg, class_name)} Horizontal Position Histogram")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_horizontal_number_density(
    df,
    class_name,
    outpath,
    pixel_size_um,
    out_w,
    out_h,
    bin_size_um,
    color,
    cfg,
    ylim=None,
    bin_areas=None
):

    class_df = df[df["class_name"] == class_name].copy()

    if bin_areas is not None:
        bins_df = bin_areas["vertical"]

        x_edges = np.concatenate([
            bins_df["x_min_um"].to_numpy(),
            [bins_df["x_max_um"].iloc[-1]]
        ])

        x_centers = bins_df["x_center_um"].to_numpy()
        stripe_area_um2 = bins_df["area_um2"].to_numpy()

    else:
        width_um = out_w * pixel_size_um
        height_um = out_h * pixel_size_um

        x_edges = np.arange(0, width_um + bin_size_um, bin_size_um)
        if len(x_edges) < 2:
            x_edges = np.array([0.0, width_um if width_um > 0 else bin_size_um])

        x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
        stripe_area_um2 = height_um * np.diff(x_edges)

    if class_df.empty:
        density = np.zeros_like(x_centers, dtype=float)
    else:
        x_um = class_df["centroid_col"].to_numpy() * pixel_size_um
        counts, _ = np.histogram(x_um, bins=x_edges)

        density = np.divide(
            counts,
            stripe_area_um2,
            out=np.zeros_like(x_centers, dtype=float),
            where=stripe_area_um2 > 0
        )

    plt.figure(figsize=(7, 5))
    plt.plot(x_centers, density, color=np.array(color) / 255.0, linewidth=2)
    plt.fill_between(x_centers, density, color=np.array(color) / 255.0, alpha=0.25)

    plt.xlabel(r"Horizontal Position / X ($\mu m$)")
    plt.ylabel(r"Number Density (particles / $\mu m^2$)")
    plt.title(f"{get_display_name(cfg, class_name)} Number Density vs Horizontal Position")

    if ylim is not None:
        plt.ylim(ylim)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_horizontal_binned_mean_median_line(
    df,
    class_name,
    outpath,
    pixel_size_um,
    out_w,
    bin_size_um,
    value_col,
    ylabel,
    title,
    color,
    cfg,
    ylim=None
):
    class_df = df[df["class_name"] == class_name].copy()
    width_um = out_w * pixel_size_um

    x_edges = np.arange(0, width_um + bin_size_um, bin_size_um)
    if len(x_edges) < 2:
        x_edges = np.array([0.0, width_um if width_um > 0 else bin_size_um])

    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])

    mean_vals = np.full_like(x_centers, np.nan, dtype=float)
    median_vals = np.full_like(x_centers, np.nan, dtype=float)

    if not class_df.empty and value_col in class_df.columns:
        x_um = class_df["centroid_col"].to_numpy() * pixel_size_um
        vals = class_df[value_col].to_numpy()

        bin_idx = np.digitize(x_um, x_edges) - 1
        valid = (
            (bin_idx >= 0)
            & (bin_idx < len(x_centers))
            & np.isfinite(vals)
        )

        for i in range(len(x_centers)):
            bin_vals = vals[valid & (bin_idx == i)]
            if len(bin_vals) > 0:
                mean_vals[i] = np.mean(bin_vals)
                median_vals[i] = np.median(bin_vals)

    phase_color = np.array(color) / 255.0

    plt.figure(figsize=(7, 5))

    plt.plot(
        x_centers,
        median_vals,
        color=phase_color,
        linewidth=2,
        linestyle="-",
        label="Median"
    )

    plt.fill_between(
        x_centers,
        median_vals,
        color=phase_color,
        alpha=0.25
    )

    plt.plot(
        x_centers,
        mean_vals,
        color=phase_color,
        linewidth=2,
        linestyle=":",
        label="Mean"
    )

    plt.xlabel(r"Horizontal Position / X ($\mu m$)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()

    if ylim is not None:
        plt.ylim(ylim)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def offset_boundaries_px(boundaries, dx_px=0.0, dy_px=0.0):
    shifted = {"exteriors": [], "interiors": []}

    for key in ["exteriors", "interiors"]:
        for arr in boundaries.get(key, []):
            arr = np.asarray(arr, dtype=float).copy()
            arr[:, 0] += dx_px
            arr[:, 1] += dy_px
            shifted[key].append(arr)

    return shifted

def get_boundary_y_bounds(*boundary_sets):
    """
    Returns global y_min, y_max across one or more boundary dictionaries.

    Boundary format:
      {
        "exteriors": [Nx2 arrays/lists],
        "interiors": [Mx2 arrays/lists],
      }
    """

    y_values = []

    for boundaries in boundary_sets:
        if boundaries is None:
            continue

        for key in ["exteriors", "interiors"]:
            for arr in boundaries.get(key, []):
                arr = np.asarray(arr, dtype=float)

                if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 2:
                    y_values.append(arr[:, 1])

    if not y_values:
        return None, None

    y_all = np.concatenate(y_values)

    finite = np.isfinite(y_all)
    if not np.any(finite):
        return None, None

    return float(np.min(y_all[finite])), float(np.max(y_all[finite]))


def flip_boundaries_y_to_build_height(boundaries, y_reference_px):
    """
    Converts image/canvas y coordinates to build-height coordinates.

    Uses:
        y_build = y_reference_px - y_image

    If y_reference_px is the section's max boundary y, then the lower edge
    of the section becomes approximately y = 0 and the upper edge becomes
    the section build height.
    """

    flipped = {"exteriors": [], "interiors": []}

    for key in ["exteriors", "interiors"]:
        for arr in boundaries.get(key, []):
            arr = np.asarray(arr, dtype=float).copy()

            if arr.ndim == 2 and arr.shape[1] >= 2:
                arr[:, 1] = float(y_reference_px) - arr[:, 1]

            flipped[key].append(arr)

    return flipped


def flip_particles_y_to_build_height(particles_df, y_reference_px):
    """
    Converts particle y-coordinate columns from image/canvas coordinates
    to build-height coordinates.

    Uses:
        y_build = y_reference_px - y_image
    """

    df = particles_df.copy()
    y_ref = float(y_reference_px)

    if "centroid_row" in df.columns:
        df["centroid_row"] = y_ref - df["centroid_row"]

    if "bbox_min_row" in df.columns and "bbox_max_row" in df.columns:
        old_min = df["bbox_min_row"].copy()
        old_max = df["bbox_max_row"].copy()

        df["bbox_min_row"] = y_ref - old_max
        df["bbox_max_row"] = y_ref - old_min

    return df

def merge_boundary_sets(boundary_sets):
    merged = {"exteriors": [], "interiors": []}

    for b in boundary_sets:
        merged["exteriors"].extend(b.get("exteriors", []))
        merged["interiors"].extend(b.get("interiors", []))

    return merged

def load_multi_section_plot_inputs(raw_cfg, logger):
    multi_cfg = raw_cfg.get("multi_section_plotting", {}) or {}
    sections = get_effective_sections(raw_cfg)

    combined_particles = []
    combined_all_boundaries = []
    combined_included_boundaries = []
    combined_sample_boundaries = []
    combined_original_summary_rows = []

    cumulative_y_um = 0.0
    max_width_px = 0
    total_height_px = 0
    total_confident_pixels = 0
    total_uncertain_pixels = 0

    base_cfg, _ = build_config_from_yaml(make_section_raw_cfg(raw_cfg, sections[0]))

    for section in sections:
        section_raw_cfg = make_section_raw_cfg(raw_cfg, section)
        section_cfg, _ = build_config_from_yaml(section_raw_cfg)

        prob_folder_name = section.get("prob_folder_name", TEST_PROB_FOLDER_NAME)
        stitching_path = get_section_stitching_path(section_cfg, section)

        timed_message(logger, f"[multi] Loading section: {section['name']}")
        timed_message(logger, f"[multi] Scene root: {section_cfg.scene_root}")
        timed_message(logger, f"[multi] Stitching CSV: {stitching_path}")

        ctx = load_plot_inputs(
            section_cfg,
            logger,
            stitching_path,
            prob_folder_name,
            section=section
        )

        combined_original_summary_rows.append(ctx["original_summary_row"])

        df = ctx["particles_df"].copy()

        offset_px = cumulative_y_um / section_cfg.pixel_size_um

        df["section_name"] = section["name"]
        df["local_centroid_row"] = df["centroid_row"]
        df["local_centroid_col"] = df["centroid_col"]

        df["centroid_row"] = df["centroid_row"] + offset_px

        for col in ["bbox_min_row", "bbox_max_row"]:
            if col in df.columns:
                df[col] = df[col] + offset_px

        combined_particles.append(df)

        combined_all_boundaries.append(
            offset_boundaries_px(ctx["all_sample_boundaries"], dy_px=offset_px)
        )

        combined_included_boundaries.append(
            offset_boundaries_px(ctx["included_sample_boundaries"], dy_px=offset_px)
        )

        combined_sample_boundaries.append(
            offset_boundaries_px(ctx["sample_boundaries"], dy_px=offset_px)
        )

        section_height_px = int(ctx["summary_row"]["mosaic_height_px"])
        section_width_px = int(ctx["summary_row"]["mosaic_width_px"])

        total_confident_pixels += int(ctx["summary_row"].get("confident_pixels", 0))
        total_uncertain_pixels += int(ctx["summary_row"].get("uncertain_pixels", 0))

        cumulative_y_um += section_height_px * section_cfg.pixel_size_um
        total_height_px += section_height_px
        max_width_px = max(max_width_px, section_width_px)

    if combined_particles:
        particles_df = pd.concat(combined_particles, ignore_index=True)
    else:
        particles_df = pd.DataFrame()

    all_sample_boundaries = merge_boundary_sets(combined_all_boundaries)
    included_sample_boundaries = merge_boundary_sets(combined_included_boundaries)
    sample_boundaries = merge_boundary_sets(combined_sample_boundaries)

    plot_folder = Path(
        multi_cfg.get(
            "combined_output_root",
            base_cfg.scene_root / "combined_plots"
        )
    )
    ensure_dir(plot_folder)

    effective_phases = get_effective_phases_of_interest(base_cfg)
    phase_color_map = get_phase_color_map(base_cfg, effective_phases)

    sample_poly = build_sample_polygon_from_boundaries(sample_boundaries)
    sample_pixels = sample_poly.area
    sample_area_um2 = sample_pixels * base_cfg.pixel_size_um**2

    summary_row = {
        "sample_pixels": sample_pixels,
        "sample_area_um2": sample_area_um2,
        "confident_pixels": total_confident_pixels,
        "uncertain_pixels": total_uncertain_pixels,
        "mosaic_width_px": max_width_px,
        "mosaic_height_px": total_height_px,
    }

    original_combined_summary_row = dict(summary_row)

    original_total_sample_pixels = sum(
        float(r.get("sample_pixels", 0.0))
        for r in combined_original_summary_rows
    )

    original_combined_summary_row["sample_pixels"] = original_total_sample_pixels
    original_combined_summary_row["sample_area_um2"] = (
        original_total_sample_pixels * base_cfg.pixel_size_um**2
    )

    for phase in effective_phases:
        phase_area_px_sum = 0.0

        for r in combined_original_summary_rows:
            section_sample_px = float(r.get("sample_pixels", 0.0))
            section_frac = float(r.get(f"{phase}_area_fraction", np.nan))

            if np.isfinite(section_frac):
                phase_area_px_sum += section_frac * section_sample_px

        original_combined_summary_row[f"{phase}_area_fraction"] = (
            phase_area_px_sum / original_total_sample_pixels
            if original_total_sample_pixels > 0
            else np.nan
        )

    for phase in effective_phases:
        phase_df = particles_df[particles_df["class_name"] == phase]

        phase_count = len(phase_df)
        phase_area_px = phase_df["area_px"].sum() if not phase_df.empty and "area_px" in phase_df.columns else 0.0

        summary_row[f"{phase}_particle_count"] = phase_count

        summary_row[f"{phase}_area_fraction"] = (
            phase_area_px / sample_pixels if sample_pixels > 0 else np.nan
        )

        summary_row[f"{phase}_number_density_per_um2"] = (
            phase_count / sample_area_um2 if sample_area_um2 > 0 else np.nan
        )

        summary_row[f"{phase}_cluster_fraction_same_threshold"] = np.nan

    build_height_bin_areas = compute_boundary_bin_areas(
        boundaries=sample_boundaries,
        bin_size_um=base_cfg.build_height_bin_size_um,
        um_per_pixel=base_cfg.pixel_size_um,
    )

    horizontal_bin_size_um = getattr(
        base_cfg,
        "horizontal_bin_size_um",
        base_cfg.build_height_bin_size_um
    )

    horizontal_bin_areas = compute_boundary_bin_areas(
        boundaries=sample_boundaries,
        bin_size_um=horizontal_bin_size_um,
        um_per_pixel=base_cfg.pixel_size_um,
    )

    return {
        "cfg": base_cfg,
        "particles_df": particles_df,
        "summary_df": pd.DataFrame([summary_row]),
        "summary_row": summary_row,
        "effective_phases": effective_phases,
        "phase_color_map": phase_color_map,
        "all_sample_boundaries": all_sample_boundaries,
        "included_sample_boundaries": included_sample_boundaries,
        "build_height_bin_areas": build_height_bin_areas,
        "horizontal_bin_areas": horizontal_bin_areas,
        "plot_folder": plot_folder,
        "sample_boundaries": sample_boundaries,
        "plot_runtime_options": get_plot_runtime_options(raw_cfg),
        "shared_axis_limits": get_shared_axis_limits(raw_cfg),
        "original_summary_row": original_combined_summary_row,
    }

def make_section_raw_cfg(raw_cfg, section):
    """
    Builds a section-specific raw config.

    Also flattens plot_toggles into the top-level config so code using
    cfg.make_... works even when toggles are stored under YAML plot_toggles.
    """

    section_raw_cfg = copy.deepcopy(raw_cfg)

    # Flatten plot_toggles into top-level keys.
    # Example:
    #   plot_toggles:
    #     make_build_height_density_per_phase: true
    # becomes:
    #   make_build_height_density_per_phase: true
    plot_toggles = section_raw_cfg.get("plot_toggles", {}) or {}

    for key, value in plot_toggles.items():
        section_raw_cfg[key] = value

    # Apply section-specific scene root.
    section_raw_cfg["scene_root"] = section["scene_root"]

    # Apply section-specific omit/mask lists.
    if "omit_tile_indices" in section:
        section_raw_cfg["omit_tile_indices"] = section["omit_tile_indices"]

    if "masked_tile_indices" in section:
        section_raw_cfg["masked_tile_indices"] = section["masked_tile_indices"]

    return section_raw_cfg

def get_effective_sections(raw_cfg):
    """
    Auto-detect plotting sections.

    Returns:
      sections: list of section dictionaries

    Rules:
      - If multi_section_plotting.sections contains entries, use them.
      - If there are no sections, create one section from the top-level scene_root.
    """

    multi_cfg = raw_cfg.get("multi_section_plotting", {}) or {}
    sections = multi_cfg.get("sections", []) or []

    valid_sections = []

    for i, section in enumerate(sections):
        if not isinstance(section, dict):
            continue

        if "scene_root" not in section:
            continue

        section_copy = copy.deepcopy(section)

        if "name" not in section_copy:
            section_copy["name"] = f"section_{i + 1}"

        valid_sections.append(section_copy)

    if valid_sections:
        return valid_sections

    return [
        {
            "name": "single",
            "scene_root": raw_cfg["scene_root"],
            "prob_folder_name": TEST_PROB_FOLDER_NAME,
            "omit_tile_indices": raw_cfg.get("omit_tile_indices", []),
            "masked_tile_indices": raw_cfg.get("masked_tile_indices", []),
        }
    ]


def is_multi_section_run(raw_cfg):
    """
    True when more than one valid section is configured.
    False for a normal/single-section run.
    """

    return len(get_effective_sections(raw_cfg)) > 1

def save_horizontal_area_fraction(
    df,
    class_name,
    outpath,
    pixel_size_um,
    out_w,
    out_h,
    bin_size_um,
    color,
    cfg,
    ylim=None,
    bin_areas=None
):
    
    class_df = df[df["class_name"] == class_name].copy()

    if bin_areas is not None:
        bins_df = bin_areas["vertical"]

        x_edges = np.concatenate([
            bins_df["x_min_um"].to_numpy(),
            [bins_df["x_max_um"].iloc[-1]]
        ])

        x_centers = bins_df["x_center_um"].to_numpy()
        stripe_area_um2 = bins_df["area_um2"].to_numpy()

    else:
        width_um = out_w * pixel_size_um
        height_um = out_h * pixel_size_um

        x_edges = np.arange(0, width_um + bin_size_um, bin_size_um)
        if len(x_edges) < 2:
            x_edges = np.array([0.0, width_um if width_um > 0 else bin_size_um])

        x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
        stripe_area_um2 = height_um * np.diff(x_edges)

    if class_df.empty:
        area_fraction = np.zeros_like(x_centers, dtype=float)
    else:
        x_um = class_df["centroid_col"].to_numpy() * pixel_size_um
        area_um2 = class_df["area_px"].to_numpy() * pixel_size_um * pixel_size_um

        area_sum, _ = np.histogram(x_um, bins=x_edges, weights=area_um2)

        area_fraction = np.divide(
            area_sum,
            stripe_area_um2,
            out=np.zeros_like(x_centers, dtype=float),
            where=stripe_area_um2 > 0
        )

    plt.figure(figsize=(7, 5))
    plt.plot(x_centers, area_fraction, color=np.array(color) / 255.0, linewidth=2)
    plt.fill_between(x_centers, area_fraction, color=np.array(color) / 255.0, alpha=0.25)

    plt.xlabel(r"Horizontal Position / X ($\mu m$)")
    plt.ylabel("Area Fraction")
    plt.title(f"{get_display_name(cfg, class_name)} Area Fraction vs Horizontal Position")

    if ylim is not None:
        plt.ylim(ylim)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def load_plot_inputs(cfg, logger, stitching_path, TEST_PROB_FOLDER_NAME, section=None):
    t0 = time.perf_counter()

    export_folder_name, plot_folder_name = derive_output_names(TEST_PROB_FOLDER_NAME)

    export_folder = cfg.scene_root / export_folder_name
    plot_folder = cfg.scene_root / plot_folder_name

    ensure_dir(plot_folder)

    particle_csv_path = export_folder / "particle_statistics.csv"
    summary_csv_path = export_folder / "summary.csv"
    all_boundary_json_path = export_folder / "all_sample_boundaries.json"
    included_boundary_json_path = export_folder / "included_sample_boundaries.json"

    if not particle_csv_path.exists():
        raise FileNotFoundError(f"Missing particle statistics CSV: {particle_csv_path}")
    if not summary_csv_path.exists():
        raise FileNotFoundError(f"Missing summary CSV: {summary_csv_path}")
    if not all_boundary_json_path.exists():
        raise FileNotFoundError(f"Missing boundary JSON: {all_boundary_json_path}")
    if not included_boundary_json_path.exists():
        raise FileNotFoundError(f"Missing boundary JSON: {included_boundary_json_path}")

    particles_df = pd.read_csv(particle_csv_path)
    summary_df = pd.read_csv(summary_csv_path)

    if len(summary_df) != 1:
        raise ValueError(f"Expected summary.csv to contain exactly one row, found {len(summary_df)}")

    summary_row = summary_df.iloc[0].to_dict()
    original_summary_row = dict(summary_row)

    all_sample_boundaries = load_boundaries_json(all_boundary_json_path)
    included_sample_boundaries = load_boundaries_json(included_boundary_json_path)

    effective_phases = get_effective_phases_of_interest(cfg)
    phase_color_map = get_phase_color_map(cfg, effective_phases)

    prob_folder = cfg.scene_root / TEST_PROB_FOLDER_NAME
    boundary_folder = cfg.scene_root / "Boundaries"

    use_json_boundaries = False

    if section is not None and any(
        key in section for key in ["middle_transform_csv", "top_transform_csv", "stitching_csv"]
    ):
        use_json_boundaries = True

    if stitching_path.exists() and boundary_folder.exists() and not use_json_boundaries:
        tile_records = build_tile_records_from_prob_folder(
            prob_folder=prob_folder,
            stitching_csv=stitching_path,
            cfg=cfg,
            section=section
        )

        if len(tile_records) == 0:
            raise ValueError(
                f"No tile records found after applying masks/omits for: {cfg.scene_root}"
            )

        boundary_files = {
            t["index"]: boundary_folder / f"tile_{t['index']:04d}_boundary.csv"
            for t in tile_records
        }

        missing_boundary_files = [
            path for path in boundary_files.values()
            if not path.exists()
        ]

        if missing_boundary_files:
            timed_message(
                logger,
                f"[setup] Missing {len(missing_boundary_files)} tile boundary files; "
                f"using included_sample_boundaries.json instead."
            )

            sample_boundaries = included_sample_boundaries

        else:
            min_x, min_y, max_x, max_y, tile_h, tile_w = compute_canvas_from_tiles(
                tile_records,
                cfg
            )

            sample_boundaries = build_outer_stitched_boundary(
                boundary_files,
                tile_records,
                min_x,
                min_y
            )

    else:
        if use_json_boundaries:
            reason = "section uses transformed/custom stitching CSV"
        else:
            reason = "normal stitching/boundary folder not found"

        timed_message(
            logger,
            f"[setup] {reason} for {cfg.scene_root}; "
            f"using included_sample_boundaries.json as sample boundaries."
        )

        sample_boundaries = included_sample_boundaries

    # -------------------------------------------------------------------------
    # Filter particles while everything is still in original image/canvas coords.
    # -------------------------------------------------------------------------

    particle_filter_buffer_px = getattr(
        cfg,
        "particle_boundary_filter_buffer_px",
        0
    )

    particles_before_filter = len(particles_df)

    particles_df = filter_particles_to_sample_boundary(
        particles_df=particles_df,
        boundaries=sample_boundaries,
        buffer_px=particle_filter_buffer_px
    )

    particles_after_filter = len(particles_df)

    timed_message(
        logger,
        f"[setup] Filtered particles to valid sample boundary: "
        f"{particles_before_filter} -> {particles_after_filter} "
        f"(removed {particles_before_filter - particles_after_filter}, "
        f"buffer_px={particle_filter_buffer_px})"
    )

    corrected_summary_row = make_corrected_summary_from_filtered_particles(
        original_summary_row=summary_row,
        particles_df=particles_df,
        boundaries=sample_boundaries,
        effective_phases=effective_phases,
        pixel_size_um=cfg.pixel_size_um
    )

    # -------------------------------------------------------------------------
    # Convert from image-y coordinates to physical build-height coordinates.
    #
    # Important:
    #   - This happens after filtering/correction in original coordinates.
    #   - This happens before bin-area calculations and plotting.
    #   - Uses all_sample_boundaries extent so omitted/included holes do not
    #     accidentally define the section height.
    # -------------------------------------------------------------------------

    flip_y_to_build_height = _as_bool(
        getattr(cfg, "flip_y_to_build_height", True)
    )

    if flip_y_to_build_height:
        y_min_px, y_max_px = get_boundary_y_bounds(all_sample_boundaries)

        if y_min_px is None or y_max_px is None or y_max_px <= y_min_px:
            timed_message(
                logger,
                "[setup] Could not determine valid boundary y-bounds; "
                "falling back to summary mosaic_height_px for Y flip."
            )

            y_min_px = 0.0
            y_max_px = float(corrected_summary_row["mosaic_height_px"])

        section_build_height_px = y_max_px - y_min_px

        particles_df = flip_particles_y_to_build_height(
            particles_df=particles_df,
            y_reference_px=y_max_px
        )

        all_sample_boundaries = flip_boundaries_y_to_build_height(
            boundaries=all_sample_boundaries,
            y_reference_px=y_max_px
        )

        included_sample_boundaries = flip_boundaries_y_to_build_height(
            boundaries=included_sample_boundaries,
            y_reference_px=y_max_px
        )

        sample_boundaries = flip_boundaries_y_to_build_height(
            boundaries=sample_boundaries,
            y_reference_px=y_max_px
        )

        corrected_summary_row["mosaic_height_px"] = int(np.ceil(section_build_height_px))

        timed_message(
            logger,
            f"[setup] Flipped Y to build-height coordinates using "
            f"y_reference_px={y_max_px:.3f}; "
            f"old_y_min={y_min_px:.3f}, old_y_max={y_max_px:.3f}, "
            f"new_section_height_px={section_build_height_px:.3f}"
        )

    summary_row = corrected_summary_row

    corrected_summary_df = pd.DataFrame([corrected_summary_row])

    corrected_summary_csv_path = export_folder / "summary_masked_corrected.csv"
    corrected_summary_df.to_csv(corrected_summary_csv_path, index=False)

    timed_message(
        logger,
        f"[setup] Saved corrected masked summary CSV: {corrected_summary_csv_path}"
    )

    build_height_bin_areas = compute_boundary_bin_areas(
        boundaries=sample_boundaries,
        bin_size_um=cfg.build_height_bin_size_um,
        um_per_pixel=cfg.pixel_size_um,
    )

    horizontal_bin_size_um = getattr(
        cfg,
        "horizontal_bin_size_um",
        cfg.build_height_bin_size_um
    )

    horizontal_bin_areas = compute_boundary_bin_areas(
        boundaries=sample_boundaries,
        bin_size_um=horizontal_bin_size_um,
        um_per_pixel=cfg.pixel_size_um,
    )

    timed_message(
        logger,
        f"[setup] Build-height bins: {len(build_height_bin_areas['horizontal'])}, "
        f"Horizontal bins: {len(horizontal_bin_areas['vertical'])}"
    )

    timed_message(
        logger,
        f"[setup] Build-height sample area sum: "
        f"{build_height_bin_areas['horizontal']['area_um2'].sum():.2f} um^2"
    )

    timed_message(
        logger,
        f"[setup]   Horizontal sample area sum: "
        f"{horizontal_bin_areas['vertical']['area_um2'].sum():.2f} um^2"
    )

    timed_message(logger, f"[setup] Loaded particles CSV: {particle_csv_path}")
    timed_message(logger, f"[setup] Loaded summary CSV: {summary_csv_path}")
    timed_message(logger, f"[setup] Loaded boundaries JSON files")
    timed_message(logger, f"[setup] load_plot_inputs total: {format_seconds(time.perf_counter() - t0)}")

    return {
        "cfg": cfg,
        "particles_df": particles_df,
        "summary_df": corrected_summary_df,
        "summary_row": summary_row,
        "effective_phases": effective_phases,
        "phase_color_map": phase_color_map,
        "all_sample_boundaries": all_sample_boundaries,
        "included_sample_boundaries": included_sample_boundaries,
        "build_height_bin_areas": build_height_bin_areas,
        "horizontal_bin_areas": horizontal_bin_areas,
        "plot_folder": plot_folder,
        "sample_boundaries": sample_boundaries,
        "original_summary_row": original_summary_row,
    }

def make_all_plots(ctx, logger):
    t0 = time.perf_counter()

    cfg = ctx["cfg"]
    particles_df = ctx["particles_df"]
    summary_row = ctx["summary_row"]
    effective_phases = ctx["effective_phases"]
    phase_color_map = ctx["phase_color_map"]
    plot_folder = ctx["plot_folder"]
    plot_data_folder = plot_folder / "plot_data"
    ensure_dir(plot_data_folder)
    build_height_bin_areas = ctx["build_height_bin_areas"]
    horizontal_bin_areas = ctx["horizontal_bin_areas"]

    plot_runtime_options = ctx.get("plot_runtime_options", {})
    shared_axis_limits = ctx.get("shared_axis_limits", {}) or {}

    auto_scale_all_axes = plot_runtime_options.get(
        "auto_scale_all_axes",
        False
    )

    plot_annotations = ctx.get("plot_annotations", {}) or {}

    show_hard_seams = _as_bool(plot_annotations.get("show_hard_seams", False))
    seam_y_px = plot_annotations.get("seam_y_px", []) if show_hard_seams else []
    seam_labels = plot_annotations.get("seam_labels", []) if show_hard_seams else []

    auto_scale_build_height_density_ylim = plot_runtime_options.get(
        "auto_scale_build_height_density_ylim",
        False
    )

    auto_scale_build_height_size_ylim = plot_runtime_options.get(
        "auto_scale_build_height_size_ylim",
        False
    )

    auto_scale_build_height_aspect_ratio_ylim = plot_runtime_options.get(
        "auto_scale_build_height_aspect_ratio_ylim",
        False
    )

    auto_scale_horizontal_density_ylim = plot_runtime_options.get(
        "auto_scale_horizontal_density_ylim",
        auto_scale_build_height_density_ylim
    )

    auto_scale_horizontal_size_ylim = plot_runtime_options.get(
        "auto_scale_horizontal_size_ylim",
        auto_scale_build_height_size_ylim
    )

    auto_scale_horizontal_aspect_ratio_ylim = plot_runtime_options.get(
        "auto_scale_horizontal_aspect_ratio_ylim",
        auto_scale_build_height_aspect_ratio_ylim
    )

    sample_pixels = float(summary_row["sample_pixels"])
    confident_pixels = int(summary_row["confident_pixels"])
    uncertain_pixels = int(summary_row["uncertain_pixels"])
    out_w = int(summary_row["mosaic_width_px"])
    out_h = int(summary_row["mosaic_height_px"])

    phase_dfs = {
        phase: particles_df[particles_df["class_name"] == phase].copy()
        for phase in effective_phases
    }

    phase_area_fraction_map = {
        phase: float(summary_row.get(f"{phase}_area_fraction", np.nan))
        for phase in effective_phases
    }

    if cfg.make_pie_confidence:
        save_pie_confidence(
            confident_pixels=confident_pixels,
            uncertain_pixels=uncertain_pixels,
            outpath=plot_folder / "pie_confident_vs_unconfident.png"
        )

    auto_scale_area_fraction_broken_bar_axes = plot_runtime_options.get(
        "auto_scale_area_fraction_broken_bar_axes",
        True
    )

    area_bar_top_ylim, area_bar_top_yticks = get_axis_spec(
        shared_axis_limits,
        "area_fraction_broken_bar_top_axis",
        auto_scale=auto_scale_area_fraction_broken_bar_axes
    )

    area_bar_bottom_ylim, area_bar_bottom_yticks = get_axis_spec(
        shared_axis_limits,
        "area_fraction_broken_bar_bottom_axis",
        auto_scale=auto_scale_area_fraction_broken_bar_axes
    )

    if cfg.make_area_fraction_stacked_bar:
        save_area_fraction_stacked_broken(
            phase_area_fraction_map=phase_area_fraction_map,
            outpath=plot_folder / "stacked_bar_phase_area_fractions_broken_y.png",
            phase_color_map=phase_color_map,
            cfg=cfg,
            top_ylim=area_bar_top_ylim,
            top_yticks=area_bar_top_yticks,
            bottom_ylim=area_bar_bottom_ylim,
            bottom_yticks=area_bar_bottom_yticks,
            title="Stacked Area Fractions, Corrected/Filtered"
        )

        original_summary_row = ctx.get("original_summary_row", None)

        if original_summary_row is not None:
            summary_phase_area_fraction_map = get_area_fraction_map_from_summary_row(
                summary_row=original_summary_row,
                effective_phases=effective_phases
            )

            save_area_fraction_stacked_broken(
                phase_area_fraction_map=summary_phase_area_fraction_map,
                outpath=plot_folder / "stacked_bar_phase_area_fractions_from_summary_broken_y.png",
                phase_color_map=phase_color_map,
                cfg=cfg,
                top_ylim=area_bar_top_ylim,
                top_yticks=area_bar_top_yticks,
                bottom_ylim=area_bar_bottom_ylim,
                bottom_yticks=area_bar_bottom_yticks,
                title="Stacked Area Fractions from Summary CSV"
            )

    phase_area_data_map = {
        phase: phase_dfs[phase]["area_um2"].dropna().to_numpy() if not phase_dfs[phase].empty else np.array([])
        for phase in effective_phases
    }

    if cfg.make_area_boxplot_combined:
        save_combined_boxplot(
            phase_data_map=phase_area_data_map,
            outpath=plot_folder / "boxplot_area_combined.png",
            ylabel=r"Particle Area ($\mu m^2$)",
            title="Particle Area Boxplot",
            phase_color_map=phase_color_map,
            cfg=cfg
        )

    for phase in effective_phases:
        vals = phase_area_data_map[phase]

        if len(vals) > 0:
            if cfg.make_area_hist_linear_per_phase:
                save_histogram(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"hist_{phase}_area.png",
                    color=phase_color_map[phase],
                    xlabel=r"Particle Area ($\mu m^2$)",
                    title=f"{get_display_name(cfg, phase)} Particle Area Histogram",
                    log_y=False,
                    xlim=get_limit(shared_axis_limits, "area_hist_xlim_by_phase", phase, auto_scale_all_axes),
                    ylim=get_limit(shared_axis_limits, "area_hist_ylim_by_phase", phase, auto_scale_all_axes)
                )

            if cfg.make_area_hist_logy_per_phase:
                save_histogram(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"hist_{phase}_area_logy.png",
                    color=phase_color_map[phase],
                    xlabel=r"Particle Area ($\mu m^2$)",
                    title=f"{get_display_name(cfg, phase)} Particle Area Histogram",
                    log_y=True,
                    xlim=get_limit(shared_axis_limits, "area_hist_xlim_by_phase", phase, auto_scale_all_axes),
                    ylim=get_limit(shared_axis_limits, "area_hist_ylim_by_phase", phase, auto_scale_all_axes)
                )

    if cfg.make_area_hist_overlay_combined:
        save_overlay_histogram(
            phase_data_map=phase_area_data_map,
            outpath=plot_folder / "hist_overlay_area_combined.png",
            xlabel=r"Particle Area ($\mu m^2$)",
            title="Particle Area Histogram Overlay",
            phase_color_map=phase_color_map,
            cfg=cfg,
            log_y=False
        )
        save_overlay_histogram(
            phase_data_map=phase_area_data_map,
            outpath=plot_folder / "hist_overlay_area_combined_logy.png",
            xlabel=r"Particle Area ($\mu m^2$)",
            title="Particle Area Histogram Overlay",
            phase_color_map=phase_color_map,
            cfg=cfg,
            log_y=True
        )

    if cfg.make_centroid_scatter_per_phase:
        for phase in effective_phases:
            save_centroid_scatter(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"scatter_{phase}_centroids.png",
                pixel_size_um=cfg.pixel_size_um,
                color=phase_color_map[phase],
                cfg=cfg,
                all_sample_boundaries=ctx["all_sample_boundaries"],
                included_sample_boundaries=ctx["included_sample_boundaries"]
            )

    if cfg.make_area_spatial_colormap:
        for phase in effective_phases:
            save_size_spatial_plot(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"spatial_{phase}_area_colormap.png",
                pixel_size_um=cfg.pixel_size_um,
                value_col="area_um2",
                value_label=r"Particle Area ($\mu m^2$)",
                title=f"{get_display_name(cfg, phase)} Particle Area Spatial Plot",
                all_sample_boundaries=ctx["all_sample_boundaries"],
                included_sample_boundaries=ctx["included_sample_boundaries"]
            )

    if cfg.make_eqdiam_spatial_colormap:
        for phase in effective_phases:
            save_size_spatial_plot(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"spatial_{phase}_eqdiam_colormap.png",
                pixel_size_um=cfg.pixel_size_um,
                value_col="equivalent_diameter_um",
                value_label=r"Equivalent Diameter ($\mu m$)",
                title=f"{get_display_name(cfg, phase)} Equivalent Diameter Spatial Plot",
                all_sample_boundaries=ctx["all_sample_boundaries"],
                included_sample_boundaries=ctx["included_sample_boundaries"]
            )

    sample_area_um2 = sample_pixels * (cfg.pixel_size_um ** 2) if sample_pixels > 0 else np.nan

    phase_density_map = {
        phase: float(summary_row.get(f"{phase}_number_density_per_um2", np.nan))
        if sample_area_um2 > 0 else np.nan
        for phase in effective_phases
    }

    if cfg.make_number_density_bar:
        save_number_density_bar(
            phase_density_map=phase_density_map,
            outpath=plot_folder / "bar_number_density_combined.png",
            phase_color_map=phase_color_map,
            cfg=cfg
        )

    if cfg.make_density_heatmaps:
        for phase in effective_phases:
            save_density_heatmap(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"heatmap_number_density_{phase}.png",
                pixel_size_um=cfg.pixel_size_um,
                out_w=out_w,
                out_h=out_h,
                bin_size_um=cfg.density_heatmap_bin_size_um,
                cfg=cfg,
                all_sample_boundaries=ctx["all_sample_boundaries"],
                included_sample_boundaries=ctx["included_sample_boundaries"],
                sample_boundaries=ctx["sample_boundaries"],
                seam_y_px=seam_y_px,
                seam_labels=seam_labels,
                clim=get_limit(
                    shared_axis_limits,
                    "density_heatmap_clim_by_phase",
                    phase,
                    auto_scale_all_axes
                )
            )

        save_density_heatmap(
            df=particles_df,
            class_name="all",
            outpath=plot_folder / "heatmap_number_density_all.png",
            pixel_size_um=cfg.pixel_size_um,
            out_w=out_w,
            out_h=out_h,
            bin_size_um=cfg.density_heatmap_bin_size_um,
            cfg=cfg,
            all_sample_boundaries=ctx["all_sample_boundaries"],
            included_sample_boundaries=ctx["included_sample_boundaries"],
            sample_boundaries=ctx["sample_boundaries"],
            seam_y_px=seam_y_px,
            seam_labels=seam_labels,
            clim=get_limit(
                shared_axis_limits,
                "density_heatmap_clim_by_phase",
                "all",
                auto_scale_all_axes
            )
        )

    if cfg.make_density_topo_plots:
        for phase in effective_phases:
            save_density_topo_plot(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"topo_number_density_{phase}.png",
                pixel_size_um=cfg.pixel_size_um,
                out_w=out_w,
                out_h=out_h,
                bin_size_um=cfg.density_heatmap_bin_size_um,
                cfg=cfg,
                all_sample_boundaries=ctx["all_sample_boundaries"],
                included_sample_boundaries=ctx["included_sample_boundaries"],
                sample_boundaries=ctx["sample_boundaries"],
                levels=cfg.topo_levels
            )

        save_density_topo_plot(
            df=particles_df,
            class_name="all",
            outpath=plot_folder / "topo_number_density_all.png",
            pixel_size_um=cfg.pixel_size_um,
            out_w=out_w,
            out_h=out_h,
            bin_size_um=cfg.density_heatmap_bin_size_um,
            cfg=cfg,
            all_sample_boundaries=ctx["all_sample_boundaries"],
            included_sample_boundaries=ctx["included_sample_boundaries"],
            sample_boundaries=ctx["sample_boundaries"],
            levels=cfg.topo_levels
        )

    if cfg.make_build_height_hist_per_phase:
        for phase in effective_phases:
            save_build_height_histogram(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"hist_build_height_{phase}.png",
                pixel_size_um=cfg.pixel_size_um,
                color=phase_color_map[phase],
                cfg=cfg,
                bins=cfg.build_height_bins
            )

    if cfg.make_build_height_density_per_phase:
        for phase in effective_phases:
            ylim = (
                None
                if auto_scale_build_height_size_ylim
                else cfg.build_height_size_ylim_by_phase.get(phase, None)
            )

            export_build_height_binned_stats_csv(
                df=particles_df,
                class_name=phase,
                outpath=plot_data_folder / f"plot_data_build_height_eqdiam_{safe_filename_part(phase)}.csv",
                pixel_size_um=cfg.pixel_size_um,
                out_h=out_h,
                bin_size_um=cfg.build_height_bin_size_um,
                value_col="equivalent_diameter_um"
            )

            save_build_height_binned_mean_median_line(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"line_build_height_mean_median_eqdiam_{phase}.png",
                pixel_size_um=cfg.pixel_size_um,
                out_h=out_h,
                bin_size_um=cfg.build_height_bin_size_um,
                value_col="equivalent_diameter_um",
                ylabel=r"Equivalent Diameter ($\mu m$)",
                title=f"{get_display_name(cfg, phase)} Mean/Median Particle Size vs Build Height",
                color=phase_color_map[phase],
                cfg=cfg,
                ylim=ylim
            )

    if cfg.make_build_height_density_per_phase:
        for phase in effective_phases:
            ylim = (
                None
                if auto_scale_build_height_density_ylim
                else cfg.build_height_density_ylim_by_phase.get(phase, None)
            )

            export_build_height_density_csv(
                df=particles_df,
                class_name=phase,
                outpath=plot_data_folder / f"plot_data_build_height_density_{safe_filename_part(phase)}.csv",
                pixel_size_um=cfg.pixel_size_um,
                out_w=out_w,
                out_h=out_h,
                bin_size_um=cfg.build_height_bin_size_um,
                bin_areas=build_height_bin_areas
            )

            save_build_height_number_density(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"line_build_height_density_{phase}.png",
                pixel_size_um=cfg.pixel_size_um,
                out_w=out_w,
                out_h=out_h,
                bin_size_um=cfg.build_height_bin_size_um,
                color=phase_color_map[phase],
                cfg=cfg,
                ylim=ylim,
                bin_areas=build_height_bin_areas
            )

    if cfg.make_build_height_density_per_phase:
        for phase in effective_phases:
            ylim = (
                None
                if auto_scale_build_height_aspect_ratio_ylim
                else cfg.build_height_aspect_ratio_ylim_by_phase.get(phase, None)
            )

            export_build_height_binned_stats_csv(
                df=particles_df,
                class_name=phase,
                outpath=plot_data_folder / f"plot_data_build_height_aspect_ratio_{safe_filename_part(phase)}.csv",
                pixel_size_um=cfg.pixel_size_um,
                out_h=out_h,
                bin_size_um=cfg.build_height_bin_size_um,
                value_col="aspect_ratio"
            )

            save_build_height_binned_mean_median_line(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"line_build_height_mean_median_aspect_ratio_{phase}.png",
                pixel_size_um=cfg.pixel_size_um,
                out_h=out_h,
                bin_size_um=cfg.build_height_bin_size_um,
                value_col="aspect_ratio",
                ylabel="Aspect Ratio",
                title=f"{get_display_name(cfg, phase)} Mean/Median Aspect Ratio vs Build Height",
                color=phase_color_map[phase],
                cfg=cfg,
                ylim=ylim
            )

    if cfg.make_build_height_area_fraction_per_phase:
        for phase in effective_phases:
            save_build_height_area_fraction(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"bar_build_height_area_fraction_{phase}.png",
                pixel_size_um=cfg.pixel_size_um,
                out_w=out_w,
                out_h=out_h,
                bin_size_um=cfg.build_height_bin_size_um,
                color=phase_color_map[phase],
                cfg=cfg,
                bin_areas=build_height_bin_areas
            )

        # -------------------------------------------------------------------------

    # Horizontal-direction / X-position plots
    #
    # These use centroid_col instead of centroid_row.
    #
    # By default, these follow the same on/off flags and bin size as the
    # build-height plots. If you later add explicit config options, the getattr
    # calls below will use them automatically.
    # -------------------------------------------------------------------------

    make_horizontal_hist_per_phase = getattr(
        cfg,
        "make_horizontal_hist_per_phase",
        cfg.make_build_height_hist_per_phase
    )

    make_horizontal_density_per_phase = getattr(
        cfg,
        "make_horizontal_density_per_phase",
        cfg.make_build_height_density_per_phase
    )

    make_horizontal_size_per_phase = getattr(
        cfg,
        "make_horizontal_size_per_phase",
        cfg.make_build_height_density_per_phase
    )

    make_horizontal_aspect_ratio_per_phase = getattr(
        cfg,
        "make_horizontal_aspect_ratio_per_phase",
        cfg.make_build_height_density_per_phase
    )

    make_horizontal_area_fraction_per_phase = getattr(
        cfg,
        "make_horizontal_area_fraction_per_phase",
        cfg.make_build_height_area_fraction_per_phase
    )

    horizontal_bin_size_um = getattr(
        cfg,
        "horizontal_bin_size_um",
        cfg.build_height_bin_size_um
    )

    if make_horizontal_hist_per_phase:
        for phase in effective_phases:
            save_horizontal_position_histogram(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"hist_horizontal_position_{phase}.png",
                pixel_size_um=cfg.pixel_size_um,
                color=phase_color_map[phase],
                cfg=cfg,
                bins=cfg.build_height_bins
            )

    if make_horizontal_density_per_phase:
        for phase in effective_phases:
            ylim = (
                None
                if auto_scale_horizontal_density_ylim
                else cfg.build_height_density_ylim_by_phase.get(phase, None)
            )

            save_horizontal_number_density(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"line_horizontal_density_{phase}.png",
                pixel_size_um=cfg.pixel_size_um,
                out_w=out_w,
                out_h=out_h,
                bin_size_um=horizontal_bin_size_um,
                color=phase_color_map[phase],
                cfg=cfg,
                ylim=ylim,
                bin_areas=horizontal_bin_areas
            )

    if make_horizontal_size_per_phase:
        for phase in effective_phases:
            ylim = (
                None
                if auto_scale_horizontal_size_ylim
                else cfg.build_height_size_ylim_by_phase.get(phase, None)
            )

            save_horizontal_binned_mean_median_line(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"line_horizontal_mean_median_eqdiam_{phase}.png",
                pixel_size_um=cfg.pixel_size_um,
                out_w=out_w,
                bin_size_um=horizontal_bin_size_um,
                value_col="equivalent_diameter_um",
                ylabel=r"Equivalent Diameter ($\mu m$)",
                title=f"{get_display_name(cfg, phase)} Mean/Median Particle Size vs Horizontal Position",
                color=phase_color_map[phase],
                cfg=cfg,
                ylim=ylim
            )

    if make_horizontal_aspect_ratio_per_phase:
        for phase in effective_phases:
            ylim = (
                None
                if auto_scale_horizontal_aspect_ratio_ylim
                else cfg.build_height_aspect_ratio_ylim_by_phase.get(phase, None)
            )

            save_horizontal_binned_mean_median_line(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"line_horizontal_mean_median_aspect_ratio_{phase}.png",
                pixel_size_um=cfg.pixel_size_um,
                out_w=out_w,
                bin_size_um=horizontal_bin_size_um,
                value_col="aspect_ratio",
                ylabel="Aspect Ratio",
                title=f"{get_display_name(cfg, phase)} Mean/Median Aspect Ratio vs Horizontal Position",
                color=phase_color_map[phase],
                cfg=cfg,
                ylim=ylim
            )

    if make_horizontal_area_fraction_per_phase:
        for phase in effective_phases:
            save_horizontal_area_fraction(
                df=particles_df,
                class_name=phase,
                outpath=plot_folder / f"bar_horizontal_area_fraction_{phase}.png",
                pixel_size_um=cfg.pixel_size_um,
                out_w=out_w,
                out_h=out_h,
                bin_size_um=horizontal_bin_size_um,
                color=phase_color_map[phase],
                cfg=cfg,
                bin_areas=horizontal_bin_areas
            )

    if cfg.exclude_border_touching_for_shape_metrics:
        phase_shape_dfs = {
            phase: phase_dfs[phase][~phase_dfs[phase]["touches_global_border"]].copy()
            for phase in effective_phases
        }
    else:
        phase_shape_dfs = {
            phase: phase_dfs[phase].copy()
            for phase in effective_phases
        }

    phase_circularity_map = {
        phase: phase_shape_dfs[phase]["circularity"].dropna().to_numpy() if not phase_shape_dfs[phase].empty else np.array([])
        for phase in effective_phases
    }

    if cfg.make_circularity_boxplot_combined:
        save_combined_boxplot(
            phase_data_map=phase_circularity_map,
            outpath=plot_folder / "boxplot_circularity_combined.png",
            ylabel="Circularity",
            title="Particle Circularity Boxplot",
            phase_color_map=phase_color_map,
            cfg=cfg,
            ylim=(0, 1.05)
        )

    if cfg.make_circularity_hist_per_phase:
        for phase in effective_phases:
            vals = phase_circularity_map[phase]
            if len(vals) > 0:
                save_histogram(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"hist_{phase}_circularity.png",
                    color=phase_color_map[phase],
                    xlabel="Circularity",
                    title=f"{get_display_name(cfg, phase)} Particle Circularity Histogram",
                    log_y=False,
                    xlim=(0, 1.05)
                )

    if cfg.make_circularity_hist_overlay:
        save_overlay_histogram(
            phase_data_map=phase_circularity_map,
            outpath=plot_folder / "hist_overlay_circularity_combined.png",
            xlabel="Circularity",
            title="Circularity Histogram Overlay",
            phase_color_map=phase_color_map,
            cfg=cfg,
            log_y=False,
            xlim=(0, 1.05)
        )

    phase_aspect_ratio_map = {
        phase: phase_shape_dfs[phase]["aspect_ratio"].dropna().to_numpy() if not phase_shape_dfs[phase].empty else np.array([])
        for phase in effective_phases
    }

    if cfg.make_aspect_ratio_boxplot_combined:
        save_combined_boxplot(
            phase_data_map=phase_aspect_ratio_map,
            outpath=plot_folder / "boxplot_aspect_ratio_combined.png",
            ylabel="Aspect Ratio",
            title="Particle Aspect Ratio Boxplot",
            phase_color_map=phase_color_map,
            cfg=cfg
        )

    if cfg.make_aspect_ratio_hist_per_phase:
        for phase in effective_phases:
            vals = phase_aspect_ratio_map[phase]
            if len(vals) > 0:
                save_histogram(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"hist_{phase}_aspect_ratio.png",
                    color=phase_color_map[phase],
                    xlabel="Aspect Ratio",
                    title=f"{get_display_name(cfg, phase)} Particle Aspect Ratio Histogram",
                    log_y=False,
                    xlim=get_limit(shared_axis_limits, "aspect_ratio_hist_xlim_by_phase", phase, auto_scale_all_axes),
                    ylim=get_limit(shared_axis_limits, "aspect_ratio_hist_ylim_by_phase", phase, auto_scale_all_axes)
                )

    if cfg.make_aspect_ratio_hist_overlay:
        save_overlay_histogram(
            phase_data_map=phase_aspect_ratio_map,
            outpath=plot_folder / "hist_overlay_aspect_ratio_combined.png",
            xlabel="Aspect Ratio",
            title="Aspect Ratio Histogram Overlay",
            phase_color_map=phase_color_map,
            cfg=cfg,
            log_y=False
        )

    phase_eqdiam_map = {
        phase: phase_shape_dfs[phase]["equivalent_diameter_um"].dropna().to_numpy() if not phase_shape_dfs[phase].empty else np.array([])
        for phase in effective_phases
    }

    if cfg.make_eqdiam_boxplot_combined:
        save_combined_boxplot_fullrange(
            phase_data_map=phase_eqdiam_map,
            outpath=plot_folder / "boxplot_equivalent_diameter_combined.png",
            ylabel=r"Equivalent Diameter ($\mu m$)",
            title="Equivalent Diameter Boxplot",
            phase_color_map=phase_color_map,
            cfg=cfg
        )

    for phase in effective_phases:
        vals = phase_eqdiam_map[phase]

        if len(vals) > 0:
            if cfg.make_eqdiam_hist_linear_per_phase:
                save_histogram(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"hist_{phase}_equivalent_diameter.png",
                    color=phase_color_map[phase],
                    xlabel=r"Equivalent Diameter ($\mu m$)",
                    title=f"{get_display_name(cfg, phase)} Equivalent Diameter Histogram",
                    log_y=False,
                    xlim=get_limit(shared_axis_limits, "eqdiam_hist_xlim_by_phase", phase, auto_scale_all_axes),
                    ylim=get_limit(shared_axis_limits, "eqdiam_hist_ylim_by_phase", phase, auto_scale_all_axes)
                )

            if cfg.make_eqdiam_hist_logy_per_phase:
                save_histogram(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"hist_{phase}_equivalent_diameter_logy.png",
                    color=phase_color_map[phase],
                    xlabel=r"Equivalent Diameter ($\mu m$)",
                    title=f"{get_display_name(cfg, phase)} Equivalent Diameter Histogram",
                    log_y=True,
                    xlim=get_limit(shared_axis_limits, "eqdiam_hist_xlim_by_phase", phase, auto_scale_all_axes),
                    ylim=get_limit(shared_axis_limits, "eqdiam_hist_ylim_by_phase", phase, auto_scale_all_axes)
                )

    if cfg.make_eqdiam_hist_overlay:
        save_overlay_histogram(
            phase_data_map=phase_eqdiam_map,
            outpath=plot_folder / "hist_overlay_equivalent_diameter_combined.png",
            xlabel=r"Equivalent Diameter ($\mu m$)",
            title="Equivalent Diameter Histogram Overlay",
            phase_color_map=phase_color_map,
            cfg=cfg,
            log_y=False
        )
        save_overlay_histogram(
            phase_data_map=phase_eqdiam_map,
            outpath=plot_folder / "hist_overlay_equivalent_diameter_combined_logy.png",
            xlabel=r"Equivalent Diameter ($\mu m$)",
            title="Equivalent Diameter Histogram Overlay",
            phase_color_map=phase_color_map,
            cfg=cfg,
            log_y=True
        )

    phase_mnn_same_map = {
        phase: phase_dfs[phase]["mnn_same_um"].dropna().to_numpy() if not phase_dfs[phase].empty else np.array([])
        for phase in effective_phases
    }
    phase_mnn_all_map = {
        phase: phase_dfs[phase]["mnn_all_um"].dropna().to_numpy() if not phase_dfs[phase].empty else np.array([])
        for phase in effective_phases
    }

    if cfg.make_mnn_same_boxplot_combined:
        save_combined_boxplot(
            phase_data_map=phase_mnn_same_map,
            outpath=plot_folder / "boxplot_mnn_same_combined.png",
            ylabel=r"Nearest Neighbor Distance ($\mu m$)",
            title="Same-Class MNN Boxplot",
            phase_color_map=phase_color_map,
            cfg=cfg
        )

    for phase in effective_phases:
        vals = phase_mnn_same_map[phase]

        if len(vals) > 0:
            if cfg.make_mnn_same_boxplot_per_phase:
                save_single_boxplot(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"boxplot_{phase}_mnn_same.png",
                    ylabel=r"Nearest Neighbor Distance ($\mu m$)",
                    title=f"{get_display_name(cfg, phase)} Same-Class MNN Boxplot",
                    color=phase_color_map[phase],
                    ylim=get_limit(shared_axis_limits, "mnn_same_boxplot_ylim_by_phase", phase, auto_scale_all_axes)
                )

            if cfg.make_mnn_same_hist_per_phase:
                save_histogram(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"hist_{phase}_mnn_same.png",
                    color=phase_color_map[phase],
                    xlabel=r"Nearest Neighbor Distance ($\mu m$)",
                    title=f"{get_display_name(cfg, phase)} Same-Class MNN Histogram",
                    log_y=False,
                    xlim=get_limit(shared_axis_limits, "mnn_same_hist_xlim_by_phase", phase, auto_scale_all_axes),
                    ylim=get_limit(shared_axis_limits, "mnn_same_hist_ylim_by_phase", phase, auto_scale_all_axes)
                )

            if cfg.make_mnn_same_spatial_per_phase:
                save_mnn_spatial_plot(
                    df=particles_df,
                    class_name=phase,
                    outpath=plot_folder / f"spatial_{phase}_mnn_same.png",
                    pixel_size_um=cfg.pixel_size_um,
                    mnn_col="mnn_same_um",
                    cfg=cfg,
                    all_sample_boundaries=ctx["all_sample_boundaries"],
                    included_sample_boundaries=ctx["included_sample_boundaries"],
                    draw_connection_lines=cfg.mnn_draw_connection_lines
                )

    if cfg.make_mnn_same_hist_overlay:
        save_overlay_histogram(
            phase_data_map=phase_mnn_same_map,
            outpath=plot_folder / "hist_overlay_mnn_same_combined.png",
            xlabel=r"Nearest Neighbor Distance ($\mu m$)",
            title="Same-Class MNN Histogram Overlay",
            phase_color_map=phase_color_map,
            cfg=cfg,
            log_y=False
        )

    if cfg.make_mnn_all_boxplot_combined:
        save_combined_boxplot(
            phase_data_map=phase_mnn_all_map,
            outpath=plot_folder / "boxplot_mnn_all_combined.png",
            ylabel=r"Nearest Neighbor Distance ($\mu m$)",
            title="All-Particle MNN Boxplot",
            phase_color_map=phase_color_map,
            cfg=cfg
        )

    for phase in effective_phases:
        vals = phase_mnn_all_map[phase]

        if len(vals) > 0:
            if cfg.make_mnn_all_boxplot_per_phase:
                save_single_boxplot(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"boxplot_{phase}_mnn_all.png",
                    ylabel=r"Nearest Neighbor Distance ($\mu m$)",
                    title=f"{get_display_name(cfg, phase)} All-Particle MNN Boxplot",
                    color=phase_color_map[phase],
                    ylim=get_limit(
                        shared_axis_limits,
                        "mnn_all_boxplot_ylim_by_phase",
                        phase,
                        auto_scale_all_axes
                    )
                )

            if cfg.make_mnn_all_hist_per_phase:
                save_histogram(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"hist_{phase}_mnn_all.png",
                    color=phase_color_map[phase],
                    xlabel=r"Nearest Neighbor Distance ($\mu m$)",
                    title=f"{get_display_name(cfg, phase)} All-Particle MNN Histogram",
                    log_y=False,
                    xlim=get_limit(
                        shared_axis_limits,
                        "mnn_all_hist_xlim_by_phase",
                        phase,
                        auto_scale_all_axes
                    ),
                    ylim=get_limit(
                        shared_axis_limits,
                        "mnn_all_hist_ylim_by_phase",
                        phase,
                        auto_scale_all_axes
                    )
                )

            if cfg.make_mnn_all_spatial_per_phase:
                save_mnn_spatial_plot(
                    df=particles_df,
                    class_name=phase,
                    outpath=plot_folder / f"spatial_{phase}_mnn_all.png",
                    pixel_size_um=cfg.pixel_size_um,
                    mnn_col="mnn_all_um",
                    cfg=cfg,
                    all_sample_boundaries=ctx["all_sample_boundaries"],
                    included_sample_boundaries=ctx["included_sample_boundaries"],
                    draw_connection_lines=cfg.mnn_draw_connection_lines
                )

    if cfg.make_mnn_all_hist_overlay:
        save_overlay_histogram(
            phase_data_map=phase_mnn_all_map,
            outpath=plot_folder / "hist_overlay_mnn_all_combined.png",
            xlabel=r"Nearest Neighbor Distance ($\mu m$)",
            title="All-Particle MNN Histogram Overlay",
            phase_color_map=phase_color_map,
            cfg=cfg,
            log_y=False
        )

    phase_cluster_fraction_map = {
        phase: float(summary_row.get(f"{phase}_cluster_fraction_same_threshold", np.nan))
        for phase in effective_phases
    }

    if cfg.make_cluster_fraction_bar:
        save_cluster_fraction_bar(
            phase_fraction_map=phase_cluster_fraction_map,
            threshold_um=cfg.cluster_threshold_um,
            outpath=plot_folder / "bar_cluster_fraction_combined.png",
            phase_color_map=phase_color_map,
            cfg=cfg
        )

    timed_message(logger, f"[timing] make_all_plots total: {format_seconds(time.perf_counter() - t0)}")

def get_section_stitching_path(section_cfg, section):
    """
    Chooses the stitching CSV for a section.

    Priority:
      1. section["stitching_csv"]
      2. section["middle_transform_csv"]
      3. section["top_transform_csv"]
      4. default Zeiss stitching CSV
    """

    for key in ["stitching_csv", "middle_transform_csv", "top_transform_csv"]:
        if key in section and section[key]:
            return Path(section[key])

    return (
        section_cfg.scene_root
        / "stitching"
        / "Zeiss_Upright_Scene_1_Brightfield_positions.csv"
    )

def main():
    raw_cfg = load_yaml_config(CONFIG_PATH)

    sections = get_effective_sections(raw_cfg)
    auto_multi_section = len(sections) > 1

    runtime_raw_cfg = copy.deepcopy(raw_cfg)
    runtime_raw_cfg.setdefault("multi_section_plotting", {})
    runtime_raw_cfg["multi_section_plotting"]["sections"] = sections

    multi_cfg = runtime_raw_cfg.get("multi_section_plotting", {}) or {}

    first_section_raw_cfg = make_section_raw_cfg(runtime_raw_cfg, sections[0])
    cfg, defaults_used = build_config_from_yaml(first_section_raw_cfg)

    if auto_multi_section:
        plot_folder = Path(
            multi_cfg.get(
                "combined_output_root",
                multi_cfg.get("separate_output_root", cfg.scene_root / "plots_together")
            )
        )
    else:
        _, plot_folder_name = derive_output_names(
            sections[0].get("prob_folder_name", TEST_PROB_FOLDER_NAME)
        )
        plot_folder = cfg.scene_root / plot_folder_name

    ensure_dir(plot_folder)

    logger = setup_logger(
        "segmentation_make_plots",
        plot_folder / PLOT_LOG_FILENAME
    )

    print_defaults_report(defaults_used, logger=logger)

    logger.info("Effective plotting sections:")
    for i, section in enumerate(sections, start=1):
        logger.info(f"  {i}. name={section.get('name')} scene_root={section.get('scene_root')}")
        logger.info(f"     prob_folder={section.get('prob_folder_name', TEST_PROB_FOLDER_NAME)}")

        if "stitching_csv" in section:
            logger.info(f"     stitching_csv={section['stitching_csv']}")
        if "middle_transform_csv" in section:
            logger.info(f"     middle_transform_csv={section['middle_transform_csv']}")
        if "top_transform_csv" in section:
            logger.info(f"     top_transform_csv={section['top_transform_csv']}")

    logger.info(f"Auto-detected mode: {'multi-section' if auto_multi_section else 'single-section'}")

    overall_t0 = time.perf_counter()

    if auto_multi_section:
        logger.info("Auto-detected multi-section plotting mode.")
        logger.info(f"Number of sections: {len(sections)}")

        base_output_folder = Path(
            multi_cfg.get(
                "separate_output_root",
                multi_cfg.get("combined_output_root", plot_folder)
            )
        )
        ensure_dir(base_output_folder)

        if multi_cfg.get("make_separate_section_plots", True):
            for section in sections:
                section_raw_cfg = make_section_raw_cfg(runtime_raw_cfg, section)
                section_cfg, _ = build_config_from_yaml(section_raw_cfg)

                prob_folder_name = section.get("prob_folder_name", TEST_PROB_FOLDER_NAME)

                section_scene_root = Path(section["scene_root"])

                if section_scene_root.name.lower() == "scene_1":
                    section_output_name = section_scene_root.parent.name
                else:
                    section_output_name = section_scene_root.name

                section_plot_folder = base_output_folder / section_output_name
                ensure_dir(section_plot_folder)

                section_logger = setup_logger(
                    f"segmentation_make_plots_{section['name']}",
                    section_plot_folder / PLOT_LOG_FILENAME
                )

                section_stitching_path = get_section_stitching_path(section_cfg, section)

                section_logger.info(f"Running separate plots for section: {section['name']}")
                section_logger.info(f"Scene root: {section_cfg.scene_root}")
                section_logger.info(f"Prob folder: {prob_folder_name}")
                section_logger.info(f"Plot folder: {section_plot_folder}")

                section_ctx = load_plot_inputs(
                    section_cfg,
                    section_logger,
                    section_stitching_path,
                    prob_folder_name,
                    section=section
                )

                section_ctx["plot_folder"] = section_plot_folder
                section_ctx["plot_runtime_options"] = get_plot_runtime_options(runtime_raw_cfg)
                section_ctx["shared_axis_limits"] = get_shared_axis_limits(runtime_raw_cfg)
                section_ctx["plot_annotations"] = runtime_raw_cfg.get("plot_annotations", {}) or {}

                make_all_plots(section_ctx, section_logger)

        if multi_cfg.get("make_combined_plots", True):
            logger.info("Running combined stacked plots.")

            combined_ctx = load_multi_section_plot_inputs(runtime_raw_cfg, logger)
            combined_ctx["plot_annotations"] = runtime_raw_cfg.get("plot_annotations", {}) or {}

            make_all_plots(combined_ctx, logger)

    else:
        section = sections[0]
        section_raw_cfg = make_section_raw_cfg(runtime_raw_cfg, section)
        section_cfg, _ = build_config_from_yaml(section_raw_cfg)

        prob_folder_name = section.get("prob_folder_name", TEST_PROB_FOLDER_NAME)

        logger.info("Auto-detected single-section plotting mode.")
        logger.info(f"Scene root: {section_cfg.scene_root}")
        logger.info(f"Prob folder: {prob_folder_name}")

        stitching_path = get_section_stitching_path(section_cfg, section)

        ctx = load_plot_inputs(
            section_cfg,
            logger,
            stitching_path,
            prob_folder_name,
            section=section
        )

        ctx["plot_runtime_options"] = get_plot_runtime_options(runtime_raw_cfg)
        ctx["shared_axis_limits"] = get_shared_axis_limits(runtime_raw_cfg)
        ctx["plot_annotations"] = runtime_raw_cfg.get("plot_annotations", {}) or {}

        make_all_plots(ctx, logger)

    elapsed = time.perf_counter() - overall_t0
    msg = f"Plot generation complete in {format_seconds(elapsed)}"
    print(msg)
    logger.info(msg)

if __name__ == "__main__":
    main()