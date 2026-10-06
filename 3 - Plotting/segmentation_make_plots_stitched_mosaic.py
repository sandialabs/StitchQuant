import time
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

CONFIG_PATH = SCRIPT_DIR / "stitched_mosaic_plotting.yaml"
TEST_PROB_FOLDER_NAME = "Prob Maps Column Downselect"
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

def build_affine_sample_boundaries_from_csv(raw_cfg, logger=None):
    """
    Builds sample boundaries directly from the affine stitching CSV.

    Uses:
      affine_stitching.affine_csv_path
      affine_stitching.scene_roots_by_source_mosaic
      affine_stitching.transform_prefix

    Boundary CSVs are expected at:
      <scene_root>/Boundaries/tile_XXXX_boundary.csv

    Boundary CSVs are expected to have x/y or col/row columns in original tile pixels.
    """

    affine_cfg = raw_cfg.get("affine_stitching", {}) or {}

    affine_csv_path = Path(affine_cfg["affine_csv_path"])
    transform_prefix = affine_cfg.get("transform_prefix", "tile_to_canvas")

    scene_roots_by_source = {
        k: Path(v)
        for k, v in affine_cfg["scene_roots_by_source_mosaic"].items()
    }

    df = pd.read_csv(affine_csv_path)

    exteriors = []
    skipped = 0

    required_cols = [
        "source_mosaic",
        "tile_filename",
        f"{transform_prefix}_m00",
        f"{transform_prefix}_m01",
        f"{transform_prefix}_m02",
        f"{transform_prefix}_m10",
        f"{transform_prefix}_m11",
        f"{transform_prefix}_m12",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Affine CSV missing required columns: {missing}")

    for _, row in df.iterrows():
        source_mosaic = row["source_mosaic"]
        tile_filename = row["tile_filename"]

        if source_mosaic not in scene_roots_by_source:
            skipped += 1
            continue

        scene_root = scene_roots_by_source[source_mosaic]
        boundary_path = scene_root / "Boundaries" / f"{Path(tile_filename).stem}_boundary.csv"

        if not boundary_path.exists():
            skipped += 1
            if logger is not None:
                logger.warning(f"Missing boundary file: {boundary_path}")
            continue

        bdf = pd.read_csv(boundary_path)

        if {"x", "y"}.issubset(bdf.columns):
            x = bdf["x"].to_numpy(dtype=float)
            y = bdf["y"].to_numpy(dtype=float)
        elif {"col", "row"}.issubset(bdf.columns):
            x = bdf["col"].to_numpy(dtype=float)
            y = bdf["row"].to_numpy(dtype=float)
        else:
            raise KeyError(
                f"Boundary file must contain either x/y or col/row columns: {boundary_path}"
            )

        m00 = float(row[f"{transform_prefix}_m00"])
        m01 = float(row[f"{transform_prefix}_m01"])
        m02 = float(row[f"{transform_prefix}_m02"])
        m10 = float(row[f"{transform_prefix}_m10"])
        m11 = float(row[f"{transform_prefix}_m11"])
        m12 = float(row[f"{transform_prefix}_m12"])

        x_canvas = m00 * x + m01 * y + m02
        y_canvas = m10 * x + m11 * y + m12

        coords = np.column_stack([x_canvas, y_canvas])

        if len(coords) >= 3:
            if not np.allclose(coords[0], coords[-1]):
                coords = np.vstack([coords, coords[0]])

            exteriors.append(coords)

    if not exteriors:
        raise RuntimeError("No affine sample boundaries were built.")

    if logger is not None:
        logger.info(
            f"[setup] Built affine sample boundaries: "
            f"{len(exteriors)} exterior polygons, skipped {skipped}"
        )

    return {
        "exteriors": exteriors,
        "interiors": []
    }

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

def build_tile_records_from_prob_folder(prob_folder: Path, stitching_csv: Path):
    """
    Builds tile_records only for tiles that exist in the prob folder.

    Expected prob filename:
        tile_0146_prob.tif

    Expected CSV columns:
        tile_filename,x_nom,y_nom
    """

    # Get tile indices that exist in prob folder
    prob_files = {
        int(p.stem.split("_")[1]): p
        for p in prob_folder.glob("tile_*_prob.tif")
    }

    tile_records = []

    with open(stitching_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            tile_filename = row["tile_filename"]  # example: tile_0146.tif
            tile_index = int(Path(tile_filename).stem.split("_")[1])

            if tile_index in prob_files:
                tile_records.append({
                    "index": tile_index,
                    "x": float(row["x_nom"]),
                    "y": float(row["y_nom"]),
                    "prob_path": prob_files[tile_index],
                })

    return tile_records

def get_plot_runtime_options(raw_cfg):
    """
    Runtime plotting options.

    Supports either YAML location:

      plot_runtime_options:
        ...

    or the preferred current location:

      analysis:
        plot_runtime_options:
          ...

    Master toggle:
      auto_scale_all_y_limits: true

    Backward-compatible master toggle:
      auto_scale_build_height_y_limits: true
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

        # Horizontal plots currently reuse the same y-limit maps as build-height plots.
        # These explicit flags let you separate them later if desired.
        "auto_scale_horizontal_density_ylim": _as_bool(
            opts.get("auto_scale_horizontal_density_ylim", master_auto_scale)
        ),
        "auto_scale_horizontal_size_ylim": _as_bool(
            opts.get("auto_scale_horizontal_size_ylim", master_auto_scale)
        ),
        "auto_scale_horizontal_aspect_ratio_ylim": _as_bool(
            opts.get("auto_scale_horizontal_aspect_ratio_ylim", master_auto_scale)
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

def save_area_fraction_stacked_broken(phase_area_fraction_map, outpath, phase_color_map, cfg):
    phase_names = list(phase_area_fraction_map.keys())
    phase_pcts = [100.0 * float(phase_area_fraction_map[p]) for p in phase_names]
    used_pct = sum(phase_pcts)
    other_pct = max(0.0, 100.0 - used_pct)

    top_visible = max(used_pct, 1.0)
    upper_ylim = top_visible * 1.15

    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1,
        sharex=True,
        figsize=(7, 6),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05}
    )

    x = [0]
    width = 0.6
    lower_top = max(0.0, 100.0 - upper_ylim)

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

    ax_top.set_ylim(lower_top, 100.0)
    ax_bottom.set_ylim(0.0, min(max(other_pct * 0.15, 1.0), 15.0))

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
    ax_top.set_title("Stacked Area Fractions (Broken Y-Axis)")

    handles = []
    labels = []

    for phase in phase_names:
        handles.append(
            plt.Rectangle((0, 0), 1, 1,
                          facecolor=_phase_rgb01(phase_color_map, phase),
                          edgecolor="black")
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

def save_histogram(data, class_label, outpath, color, xlabel, title, log_y=False, bins=30, xlim=None):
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

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def save_overlay_histogram(phase_data_map, outpath, xlabel, title, phase_color_map, cfg, bins=30, log_y=False, xlim=None):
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
        plt.gca().invert_yaxis()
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
    plt.gca().invert_yaxis()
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
        plt.gca().invert_yaxis()
        plt.gca().set_aspect("equal", adjustable="box")
        plt.tight_layout()
        plt.savefig(outpath, dpi=200)
        plt.close()
        return

    x_um = valid["centroid_col"].to_numpy() * pixel_size_um
    y_um = valid["centroid_row"].to_numpy() * pixel_size_um
    vals = valid[value_col].to_numpy()

    sc = plt.scatter(x_um, y_um, c=vals, cmap="viridis", s=20, alpha=0.85)
    plt.colorbar(sc, label=value_label)

    plt.xlabel(r"Centroid X ($\mu m$)")
    plt.ylabel(r"Build Height / Y ($\mu m$)")
    plt.title(title)
    plt.gca().invert_yaxis()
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
                         sample_boundaries=None):
    title_name = "All" if class_name == "all" else get_display_name(cfg, class_name)

    heat, _, _, _, _, width_um, height_um = _compute_density_grid(
        df=df,
        class_name=class_name,
        pixel_size_um=pixel_size_um,
        out_w=out_w,
        out_h=out_h,
        bin_size_um=bin_size_um,
        boundaries=sample_boundaries
    )

    plt.figure(figsize=(8, 6))
    plt.imshow(
        heat,
        origin="upper",
        cmap="hot",
        extent=[0, width_um, height_um, 0],
        aspect="equal"
    )

    #plot_sample_boundaries(
    #    pixel_size_um=pixel_size_um,
    #    all_sample_boundaries=all_sample_boundaries,
    #    included_sample_boundaries=included_sample_boundaries
    #)

    plt.colorbar(label=r"Local Number Density (particles / $\mu m^2$)")
    plt.xlabel(r"X ($\mu m$)")
    plt.ylabel(r"Build Height / Y ($\mu m$)")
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
        cf = plt.contourf(X, Y, heat, levels=levels, cmap="viridis")
        plt.contour(X, Y, heat, levels=levels, colors="k", linewidths=0.4, alpha=0.5)
        plt.colorbar(cf, label=r"Local Number Density (particles / $\mu m^2$)")

    #plot_sample_boundaries(
    #    pixel_size_um=pixel_size_um,
    #    all_sample_boundaries=all_sample_boundaries,
    #    included_sample_boundaries=included_sample_boundaries
    #)

    plt.xlabel(r"X ($\mu m$)")
    plt.ylabel(r"Build Height / Y ($\mu m$)")
    plt.title(f"{title_name} Particle Number Density Filled Contour")
    plt.gca().invert_yaxis()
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
        plt.gca().invert_yaxis()
        plt.gca().set_aspect("equal", adjustable="box")
        plt.tight_layout()
        plt.savefig(outpath, dpi=200)
        plt.close()
        return

    x_um = valid["centroid_col"].to_numpy() * pixel_size_um
    y_um = valid["centroid_row"].to_numpy() * pixel_size_um
    mnn_vals = valid[mnn_col].to_numpy()

    sc = plt.scatter(x_um, y_um, c=mnn_vals, cmap="viridis", s=20, alpha=0.85)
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
    plt.gca().invert_yaxis()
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
        plt.gca().invert_xaxis()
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

        y_centers = bins_df["y_center_um"].to_numpy()
        bin_area_um2 = bins_df["area_um2"].to_numpy()

    else:
        width_um = out_w * pixel_size_um
        height_um = out_h * pixel_size_um

        y_edges = np.arange(0, height_um + bin_size_um, bin_size_um)
        if len(y_edges) < 2:
            y_edges = np.array([0.0, height_um if height_um > 0 else bin_size_um])

        y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
        bin_area_um2 = width_um * np.diff(y_edges)

    if class_df.empty:
        density = np.zeros_like(y_centers, dtype=float)
    else:
        y_um = class_df["centroid_row"].to_numpy() * pixel_size_um
        counts, _ = np.histogram(y_um, bins=y_edges)

        density = np.divide(
            counts,
            bin_area_um2,
            out=np.zeros_like(y_centers, dtype=float),
            where=bin_area_um2 > 0
        )

    plt.figure(figsize=(7, 5))
    plt.plot(y_centers, density, color=np.array(color) / 255.0, linewidth=2)
    plt.fill_between(y_centers, density, color=np.array(color) / 255.0, alpha=0.25)

    plt.xlabel(r"Build Height / Y ($\mu m$)")
    plt.ylabel(r"Number Density (particles / $\mu m^2$)")
    plt.title(f"{get_display_name(cfg, class_name)} Number Density vs Build Height")

    if ylim is not None:
        plt.ylim(ylim)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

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

def load_plot_inputs(cfg, raw_cfg, logger, TEST_PROB_FOLDER_NAME):
    t0 = time.perf_counter()

    export_folder = cfg.scene_root / EXPORT_FOLDER_NAME
    plot_folder = cfg.scene_root / PLOT_FOLDER_NAME

    ensure_dir(plot_folder)

    particle_csv_path = export_folder / "particle_statistics.csv"
    summary_csv_path = export_folder / "summary.csv"
    #all_boundary_json_path = export_folder / "all_sample_boundaries.json"
    #included_boundary_json_path = export_folder / "included_sample_boundaries.json"

    if not particle_csv_path.exists():
        raise FileNotFoundError(f"Missing particle statistics CSV: {particle_csv_path}")
    if not summary_csv_path.exists():
        raise FileNotFoundError(f"Missing summary CSV: {summary_csv_path}")
    #if not all_boundary_json_path.exists():
    #    raise FileNotFoundError(f"Missing boundary JSON: {all_boundary_json_path}")
    #if not included_boundary_json_path.exists():
    #    raise FileNotFoundError(f"Missing boundary JSON: {included_boundary_json_path}")

    particles_df = pd.read_csv(particle_csv_path)
    summary_df = pd.read_csv(summary_csv_path)

    if len(summary_df) != 1:
        raise ValueError(f"Expected summary.csv to contain exactly one row, found {len(summary_df)}")

    summary_row = summary_df.iloc[0].to_dict()

    #all_sample_boundaries = load_boundaries_json(all_boundary_json_path)
    #included_sample_boundaries = load_boundaries_json(included_boundary_json_path)

    effective_phases = get_effective_phases_of_interest(cfg)
    phase_color_map = get_phase_color_map(cfg, effective_phases)

    sample_boundaries = build_affine_sample_boundaries_from_csv(
        raw_cfg=raw_cfg,
        logger=logger
    )

    all_sample_boundaries = sample_boundaries
    included_sample_boundaries = sample_boundaries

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

    corrected_summary_df = pd.DataFrame([corrected_summary_row])

    corrected_summary_csv_path = export_folder / "summary_masked_corrected.csv"
    corrected_summary_df.to_csv(corrected_summary_csv_path, index=False)

    timed_message(
        logger,
        f"[setup] Saved corrected masked summary CSV: {corrected_summary_csv_path}"
    )

    summary_row = corrected_summary_row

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
    timed_message(logger, f"[setup] Built affine sample boundaries from affine CSV")
    timed_message(logger, f"[setup] load_plot_inputs total: {format_seconds(time.perf_counter() - t0)}")

    return {
        "cfg": cfg,
        "particles_df": particles_df,
        "summary_df": summary_df,
        "summary_row": summary_row,
        "effective_phases": effective_phases,
        "phase_color_map": phase_color_map,
        "all_sample_boundaries": all_sample_boundaries,
        "included_sample_boundaries": included_sample_boundaries,
        "build_height_bin_areas": build_height_bin_areas,
        "horizontal_bin_areas": horizontal_bin_areas,
        "plot_folder": plot_folder,
        "sample_boundaries": sample_boundaries
    }

def make_all_plots(ctx, logger):
    t0 = time.perf_counter()

    cfg = ctx["cfg"]
    particles_df = ctx["particles_df"]
    summary_row = ctx["summary_row"]
    effective_phases = ctx["effective_phases"]
    phase_color_map = ctx["phase_color_map"]
    plot_folder = ctx["plot_folder"]
    build_height_bin_areas = ctx["build_height_bin_areas"]
    horizontal_bin_areas = ctx["horizontal_bin_areas"]

    plot_runtime_options = ctx.get("plot_runtime_options", {})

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

    if cfg.make_area_fraction_stacked_bar:
        save_area_fraction_stacked_broken(
            phase_area_fraction_map=phase_area_fraction_map,
            outpath=plot_folder / "stacked_bar_phase_area_fractions_broken_y.png",
            phase_color_map=phase_color_map,
            cfg=cfg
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
                    log_y=False
                )
            if cfg.make_area_hist_logy_per_phase:
                save_histogram(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"hist_{phase}_area_logy.png",
                    color=phase_color_map[phase],
                    xlabel=r"Particle Area ($\mu m^2$)",
                    title=f"{get_display_name(cfg, phase)} Particle Area Histogram",
                    log_y=True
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
                sample_boundaries=ctx["sample_boundaries"]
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
            sample_boundaries=ctx["sample_boundaries"]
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
                    log_y=False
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
                    log_y=False
                )
            if cfg.make_eqdiam_hist_logy_per_phase:
                save_histogram(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"hist_{phase}_equivalent_diameter_logy.png",
                    color=phase_color_map[phase],
                    xlabel=r"Equivalent Diameter ($\mu m$)",
                    title=f"{get_display_name(cfg, phase)} Equivalent Diameter Histogram",
                    log_y=True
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
                    color=phase_color_map[phase]
                )
            if cfg.make_mnn_same_hist_per_phase:
                save_histogram(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"hist_{phase}_mnn_same.png",
                    color=phase_color_map[phase],
                    xlabel=r"Nearest Neighbor Distance ($\mu m$)",
                    title=f"{get_display_name(cfg, phase)} Same-Class MNN Histogram",
                    log_y=False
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
                    color=phase_color_map[phase]
                )
            if cfg.make_mnn_all_hist_per_phase:
                save_histogram(
                    vals,
                    get_display_name(cfg, phase),
                    plot_folder / f"hist_{phase}_mnn_all.png",
                    color=phase_color_map[phase],
                    xlabel=r"Nearest Neighbor Distance ($\mu m$)",
                    title=f"{get_display_name(cfg, phase)} All-Particle MNN Histogram",
                    log_y=False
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

def main():
    raw_cfg = load_yaml_config(CONFIG_PATH)
    cfg, defaults_used = build_config_from_yaml(raw_cfg)

    plot_folder = cfg.scene_root / PLOT_FOLDER_NAME
    ensure_dir(plot_folder)

    logger = setup_logger("segmentation_make_plots", plot_folder / PLOT_LOG_FILENAME)

    print_defaults_report(defaults_used, logger=logger)
    logger.info(f"Scene root: {cfg.scene_root}")
    logger.info(f"Using export folder: {cfg.scene_root / EXPORT_FOLDER_NAME}")
    logger.info(f"Using plot folder: {plot_folder}")

    overall_t0 = time.perf_counter()

    ctx = load_plot_inputs(cfg, raw_cfg, logger, TEST_PROB_FOLDER_NAME)
    ctx["plot_runtime_options"] = get_plot_runtime_options(raw_cfg)
    make_all_plots(ctx, logger)

    elapsed = time.perf_counter() - overall_t0
    msg = f"Plot generation complete in {format_seconds(elapsed)}"
    print(msg)
    logger.info(msg)

if __name__ == "__main__":
    main()