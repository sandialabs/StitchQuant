# segmentation_compare_feedstock_vs_builds.py

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely.prepared import prep
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_SCRIPTS_DIR = SCRIPT_DIR.parent
MISC_SCRIPTS_DIR = PYTHON_SCRIPTS_DIR / "5 - Miscellaneous Scripts"

if str(MISC_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(MISC_SCRIPTS_DIR))

from segmentation_common import (
    ensure_dir,
    load_yaml_config,
    build_outer_stitched_boundary,
)

sns.set_theme(style="whitegrid")

DEFAULT_CONFIG_PATH = SCRIPT_DIR / "Comparison_plotting.yaml"

DEFAULT_COLOR_CYCLE = [
    (255, 140, 0),
    (0, 180, 255),
    (0, 160, 80),
    (220, 50, 50),
    (140, 80, 180),
    (150, 90, 40),
    (220, 105, 180),
    (120, 120, 120),
]

def parse_tile_index_from_name(tile_filename):
    stem = Path(str(tile_filename)).stem
    match = re.search(r"tile_(\d+)", stem)

    if not match:
        raise ValueError(f"Could not parse tile index from filename: {tile_filename}")

    return int(match.group(1))


def row_passes_stitching_filters(row, stitching_options):
    row_filters = stitching_options.get("row_filters", {}) or {}

    for col, expected in row_filters.items():
        if col not in row:
            raise ValueError(f"Requested stitching row filter column not found: {col}")

        row_value = str(row[col])

        if isinstance(expected, (list, tuple, set)):
            allowed = {str(v) for v in expected}
            if row_value not in allowed:
                return False
        else:
            if row_value != str(expected):
                return False

    return True


def choose_stitching_xy_columns(fieldnames, stitching_options):
    fieldnames = set(fieldnames or [])

    x_col = stitching_options.get("x_col", None)
    y_col = stitching_options.get("y_col", None)

    if x_col is not None or y_col is not None:
        if x_col is None or y_col is None:
            raise ValueError("Both x_col and y_col must be provided.")

        missing = {x_col, y_col} - fieldnames

        if missing:
            raise ValueError(f"Configured stitching coordinate columns missing: {missing}")

        return x_col, y_col

    candidate_pairs = [
        ("x_nom", "y_nom"),
        ("x_ref", "y_ref"),
        ("x_nom_original", "y_nom_original"),
        ("x_canvas_downscaled", "y_canvas_downscaled"),
    ]

    for candidate_x, candidate_y in candidate_pairs:
        if candidate_x in fieldnames and candidate_y in fieldnames:
            return candidate_x, candidate_y

    raise ValueError(
        "Could not determine stitching coordinate columns. "
        "Set stitching_options.x_col and stitching_options.y_col."
    )

def get_group_plot_style(raw_cfg, group_label, index=0):
    style_map = raw_cfg.get("group_plot_styles", {}) or {}
    style = style_map.get(group_label, {}) or {}

    color = style.get("color", DEFAULT_COLOR_CYCLE[index % len(DEFAULT_COLOR_CYCLE)])
    marker = style.get("marker", "o")
    linestyle = style.get("linestyle", "-")
    markerfacecolor = style.get("markerfacecolor", None)

    return {
        "color": rgb01(color),
        "marker": marker,
        "linestyle": linestyle,
        "markerfacecolor": markerfacecolor,
    }

def get_group_family(raw_cfg, group_label):
    family_map = raw_cfg.get("group_families", {}) or {}
    return family_map.get(group_label, group_label)


def get_family_color(raw_cfg, group_label, index=0):
    family = get_group_family(raw_cfg, group_label)
    family_styles = raw_cfg.get("family_plot_styles", {}) or {}
    style = family_styles.get(family, {}) or {}

    if "color" in style:
        return rgb01(style["color"])

    return rgb01(get_group_color(raw_cfg, group_label, index))


def get_grouped_x_positions(raw_cfg, plot_groups, gap=0.45):
    positions = []
    x = 0.0
    previous_family = None

    for group_label in plot_groups:
        family = get_group_family(raw_cfg, group_label)

        if previous_family is not None and family != previous_family:
            x += gap

        positions.append(x)
        x += 1.0
        previous_family = family

    return positions

def derive_scene_root_from_tile_path(tile_path, raw_tile_folder_name="Column Downselect raw tiles"):
    tile_path = Path(str(tile_path))

    if tile_path.parent.name == raw_tile_folder_name:
        return tile_path.parent.parent

    # Fallback: assume tile_path is <scene_root>/<some_tile_folder>/tile_####.tif
    return tile_path.parent.parent


def derive_prob_path_from_tile_path(row, probability_maps_folder_name, raw_tile_folder_name):
    tile_filename = row["tile_filename"]
    tile_stem = Path(str(tile_filename)).stem

    scene_root = derive_scene_root_from_tile_path(
        row["tile_path"],
        raw_tile_folder_name=raw_tile_folder_name,
    )

    return scene_root / probability_maps_folder_name / f"{tile_stem}_prob.tif"


def derive_boundary_path_from_tile_path(row, raw_tile_folder_name):
    tile_filename = row["tile_filename"]
    tile_stem = Path(str(tile_filename)).stem

    scene_root = derive_scene_root_from_tile_path(
        row["tile_path"],
        raw_tile_folder_name=raw_tile_folder_name,
    )

    return scene_root / "Boundaries" / f"{tile_stem}_boundary.csv"


def derive_output_names(prob_folder_name):
    prefix = "Prob Maps"
    suffix = prob_folder_name[len(prefix):].strip() if prob_folder_name.startswith(prefix) else ""

    if suffix:
        return f"Particle Exports {suffix}", f"Plots From CSV {suffix}"

    return "Particle Exports", "Plots From CSV"


def safe_name(text):
    text = str(text).strip()
    text = re.sub(r"[^\w\-]+", "_", text)
    return text.strip("_")


def rgb01(rgb):
    return np.asarray(rgb, dtype=float) / 255.0


def get_display_name(raw_cfg, phase):
    return (raw_cfg.get("phase_display_names", {}) or {}).get(phase, phase)

def get_group_color(raw_cfg, group_label, index=0):
    color_map = raw_cfg.get("group_colors", {}) or {}
    if group_label in color_map:
        return tuple(color_map[group_label])
    return DEFAULT_COLOR_CYCLE[index % len(DEFAULT_COLOR_CYCLE)]

def get_phase_color(raw_cfg, phase, index=0):
    color_map = raw_cfg.get("phase_colors", {}) or {}
    if phase in color_map:
        return tuple(color_map[phase])
    return DEFAULT_COLOR_CYCLE[index % len(DEFAULT_COLOR_CYCLE)]


def build_tile_records_from_prob_folder(
    prob_folder: Path,
    stitching_csv: Path,
    probability_maps_folder_name=None,
    stitching_options=None,
):
    stitching_options = stitching_options or {}

    prob_map_path_mode = stitching_options.get("prob_map_path_mode", "folder_scan")
    raw_tile_folder_name = stitching_options.get(
        "raw_tile_folder_name",
        "Column Downselect raw tiles",
    )

    tile_records = []

    if prob_map_path_mode == "from_tile_path_sibling":
        if probability_maps_folder_name is None:
            probability_maps_folder_name = prob_folder.name

        with open(stitching_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            required = {"tile_filename", "tile_path"}
            missing = required - set(reader.fieldnames or [])

            if missing:
                raise ValueError(
                    f"Stitching CSV missing columns {missing}: {stitching_csv}"
                )

            x_col, y_col = choose_stitching_xy_columns(
                reader.fieldnames,
                stitching_options,
            )

            coordinate_scale = float(stitching_options.get("coordinate_scale", 1.0))

            missing_prob_paths = []
            missing_boundary_paths = []

            for row_number, row in enumerate(reader):
                if not row_passes_stitching_filters(row, stitching_options):
                    continue

                tile_filename = row["tile_filename"]
                tile_index = parse_tile_index_from_name(tile_filename)

                prob_path = derive_prob_path_from_tile_path(
                    row=row,
                    probability_maps_folder_name=probability_maps_folder_name,
                    raw_tile_folder_name=raw_tile_folder_name,
                )

                boundary_path = derive_boundary_path_from_tile_path(
                    row=row,
                    raw_tile_folder_name=raw_tile_folder_name,
                )

                if not prob_path.exists():
                    missing_prob_paths.append(prob_path)
                    continue

                if not boundary_path.exists():
                    missing_boundary_paths.append(boundary_path)
                    continue

                tile_records.append({
                    # Use a synthetic unique index because combined CSVs can contain
                    # repeated tile numbers from Top_Top, Top_Middle, Top_Bottom, etc.
                    "index": len(tile_records),

                    # Preserve the original tile number for debugging.
                    "tile_index": tile_index,

                    "x": float(row[x_col]) * coordinate_scale,
                    "y": float(row[y_col]) * coordinate_scale,
                    "prob_path": prob_path,
                    "boundary_path": boundary_path,

                    "tile_filename": tile_filename,
                    "tile_path": row["tile_path"],
                    "source_mosaic": row.get("source_mosaic", ""),
                    "kind": row.get("kind", ""),
                    "x_source_col": x_col,
                    "y_source_col": y_col,
                })

        if not tile_records:
            details = [
                f"No usable tile records found using CSV-derived probability-map paths.",
                f"stitching_csv: {stitching_csv}",
                f"probability_maps_folder_name: {probability_maps_folder_name}",
            ]

            if missing_prob_paths:
                details.append("First missing probability maps:")
                details.extend(str(p) for p in missing_prob_paths[:10])

            if missing_boundary_paths:
                details.append("First missing boundary files:")
                details.extend(str(p) for p in missing_boundary_paths[:10])

            raise RuntimeError("\n".join(details))

        if missing_prob_paths:
            print(
                f"Warning: skipped {len(missing_prob_paths)} rows because derived "
                f"probability maps were missing. First few:"
            )
            for p in missing_prob_paths[:5]:
                print(f"  {p}")

        if missing_boundary_paths:
            print(
                f"Warning: skipped {len(missing_boundary_paths)} rows because derived "
                f"boundary files were missing. First few:"
            )
            for p in missing_boundary_paths[:5]:
                print(f"  {p}")

        return tile_records

    # Original behavior: scan one probability-map folder and match by tile index.
    prob_files = {}

    for p in prob_folder.glob("tile_*_prob.tif"):
        try:
            tile_idx = parse_tile_index_from_name(p.name)
        except ValueError:
            continue

        prob_files[tile_idx] = p

    if not prob_files:
        raise FileNotFoundError(f"No tile_*_prob.tif files found in {prob_folder}")

    with open(stitching_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        required = {"tile_filename", "x_nom", "y_nom"}
        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(f"Stitching CSV missing columns {missing}: {stitching_csv}")

        for row in reader:
            tile_filename = row["tile_filename"]
            tile_index = parse_tile_index_from_name(tile_filename)

            if tile_index in prob_files:
                tile_records.append({
                    "index": tile_index,
                    "tile_index": tile_index,
                    "x": float(row["x_nom"]),
                    "y": float(row["y_nom"]),
                    "prob_path": prob_files[tile_index],
                })

    if not tile_records:
        raise RuntimeError(f"No stitching rows matched probability maps in {prob_folder}")

    return tile_records

def build_sample_polygon_from_boundaries(boundaries, buffer_px=0):
    def make_valid_polygon(coords):
        if coords is None or len(coords) < 3:
            return None

        poly = Polygon(coords)

        if not poly.is_valid:
            poly = poly.buffer(0)

        if poly.is_empty or poly.area <= 0:
            return None

        return poly

    exterior_polys = []

    for exterior in boundaries.get("exteriors", []):
        poly = make_valid_polygon(exterior)
        if poly is not None:
            exterior_polys.append(poly)

    if not exterior_polys:
        raise ValueError("No valid exterior polygons found.")

    sample_poly = unary_union(exterior_polys)

    interior_polys = []

    for interior in boundaries.get("interiors", []):
        poly = make_valid_polygon(interior)
        if poly is not None:
            interior_polys.append(poly)

    if interior_polys:
        sample_poly = sample_poly.difference(unary_union(interior_polys))

    if buffer_px != 0:
        sample_poly = sample_poly.buffer(buffer_px)

    if sample_poly.is_empty:
        raise ValueError("Sample polygon is empty.")

    return sample_poly

def save_metric_histline_per_phase(
    all_particles,
    raw_cfg,
    metric_col,
    xlabel,
    filename_prefix,
    bins=30,
):
    outdir = Path(raw_cfg["output_folder"])
    group_order = [g["label"] for g in raw_cfg["groups"]]

    hist_opts = raw_cfg.get("histline_options", {}) or {}
    bins = int(hist_opts.get("bins", bins))

    global_xlims = hist_opts.get("xlims", {}) or {}
    phase_xlims = hist_opts.get("xlims_by_phase", {}) or {}

    shape_df = get_shape_filtered_particles(all_particles, raw_cfg)

    if metric_col not in shape_df.columns:
        print(f"Skipping {metric_col}: column not found.")
        return

    for phase_cfg in raw_cfg.get("phase_comparisons", []):
        plot_label = phase_cfg["plot_label"]
        class_map = phase_cfg["classes"]

        xlim = None

        if plot_label in phase_xlims:
            xlim = phase_xlims[plot_label].get(metric_col, None)

        if xlim is None:
            xlim = global_xlims.get(metric_col, None)

        if xlim is not None:
            xlim = tuple(float(v) for v in xlim)

        group_values = {}

        for group_label in group_order:
            class_name = class_map.get(group_label, None)
            if class_name is None:
                continue

            sub = shape_df[
                (shape_df["group_label"] == group_label)
                & (shape_df["class_name"] == class_name)
            ]

            vals = pd.to_numeric(sub[metric_col], errors="coerce").dropna().to_numpy()

            if xlim is not None:
                vals = vals[(vals >= xlim[0]) & (vals <= xlim[1])]

            if len(vals) > 0:
                group_values[group_label] = vals

        fig, ax = plt.subplots(figsize=(7, 5))

        if not group_values:
            ax.text(0.5, 0.5, "No data in selected limits", ha="center", va="center")
            ax.axis("off")
        else:
            if xlim is not None:
                bin_edges = np.linspace(xlim[0], xlim[1], bins + 1)
            else:
                all_vals = np.concatenate(list(group_values.values()))
                bin_edges = np.histogram_bin_edges(all_vals, bins=bins)

            for group_label in group_order:
                vals = group_values.get(group_label, None)

                if vals is None or len(vals) == 0:
                    continue

                counts, edges = np.histogram(vals, bins=bin_edges)

                if counts.sum() > 0:
                    y = 100.0 * counts / counts.sum()
                else:
                    y = counts.astype(float)

                x = 0.5 * (edges[:-1] + edges[1:])

                group_index = group_order.index(group_label)
                style = get_group_plot_style(raw_cfg, group_label, group_index)

                plot_kwargs = {
                    "color": style["color"],
                    "linestyle": style["linestyle"],
                    "linewidth": 2.5,
                    "label": group_label,
                }

                if style["marker"] is not None:
                    plot_kwargs["marker"] = style["marker"]
                    plot_kwargs["markersize"] = 5

                    if style["markerfacecolor"] == "none":
                        plot_kwargs["markerfacecolor"] = "none"
                        plot_kwargs["markeredgecolor"] = style["color"]

                ax.plot(x, y, **plot_kwargs)

            ax.set_xlabel(xlabel)
            ax.set_ylabel("Particles (%)")

            if xlim is not None:
                ax.set_xlim(xlim)

            ax.legend(frameon=True)

        ax.set_title(f"{plot_label}: {xlabel} Distribution")
        fig.tight_layout()

        outpath = outdir / f"{filename_prefix}_{safe_name(plot_label)}.png"
        fig.savefig(outpath, dpi=200)
        plt.close(fig)

        
def filter_particles_to_sample_boundary(particles_df, boundaries, buffer_px=0):
    if particles_df.empty:
        return particles_df.copy()

    required_cols = {"centroid_col", "centroid_row"}
    missing = required_cols - set(particles_df.columns)

    if missing:
        raise KeyError(f"Missing particle centroid columns: {missing}")

    sample_poly = build_sample_polygon_from_boundaries(boundaries, buffer_px=buffer_px)
    prepared_poly = prep(sample_poly)

    keep = [
        prepared_poly.covers(Point(float(x), float(y)))
        for x, y in zip(particles_df["centroid_col"], particles_df["centroid_row"])
    ]

    return particles_df.loc[np.asarray(keep, dtype=bool)].copy()


def make_corrected_summary(original_summary_row, particles_df, boundaries, pixel_size_um):
    corrected = dict(original_summary_row)

    sample_area_px = float(corrected.get("sample_pixels", np.nan))
    sample_area_um2 = sample_area_px * pixel_size_um ** 2

    corrected["sample_area_um2"] = sample_area_um2

    if "class_name" in particles_df.columns:
        phases = sorted(particles_df["class_name"].dropna().unique())
    else:
        phases = []

    for phase in phases:
        phase_df = particles_df[particles_df["class_name"] == phase]

        if "area_px" in phase_df.columns:
            phase_area_px = float(phase_df["area_px"].sum())
        elif "area_um2" in phase_df.columns:
            phase_area_px = float(phase_df["area_um2"].sum()) / pixel_size_um ** 2
        else:
            phase_area_px = 0.0

        corrected[f"{phase}_area_fraction"] = (
            phase_area_px / sample_area_px if sample_area_px > 0 else np.nan
        )
        corrected[f"{phase}_number_density_per_um2"] = (
            len(phase_df) / sample_area_um2 if sample_area_um2 > 0 else np.nan
        )

    return corrected


def get_scene_boundaries(scene_root, prob_folder_name, stitching_csv, stitching_options=None):
    prob_folder = scene_root / prob_folder_name
    boundary_folder = scene_root / "Boundaries"

    tile_records = build_tile_records_from_prob_folder(
        prob_folder=prob_folder,
        stitching_csv=stitching_csv,
        probability_maps_folder_name=prob_folder_name,
        stitching_options=stitching_options,
    )

    min_x = min(int(round(t["x"])) for t in tile_records)
    min_y = min(int(round(t["y"])) for t in tile_records)

    boundary_files = {}

    for t in tile_records:
        if "boundary_path" in t:
            boundary_files[t["index"]] = Path(t["boundary_path"])
        else:
            boundary_files[t["index"]] = boundary_folder / f"tile_{t['index']:04d}_boundary.csv"

    missing = [p for p in boundary_files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing boundary CSV files, first few:\n" +
            "\n".join(str(p) for p in missing[:10])
        )

    return build_outer_stitched_boundary(
        boundary_files=boundary_files,
        tiles_for_boundary=tile_records,
        min_x=min_x,
        min_y=min_y,
    )


def load_or_create_corrected_scene(scene_cfg, raw_cfg):
    scene_root = Path(scene_cfg["scene_root"])
    stitching_csv = Path(scene_cfg["stitching_csv"])

    prob_folder_name = scene_cfg.get(
        "probability_maps_folder_name",
        raw_cfg["probability_maps_folder_name"],
    )
    pixel_size_um = float(raw_cfg["pixel_size_um"])

    use_cached = bool(raw_cfg.get("use_cached_corrected_csvs", True))
    write_if_missing = bool(raw_cfg.get("write_corrected_csvs_if_missing", True))

    export_folder_name = scene_cfg.get("particle_exports_folder_name", None)

    if export_folder_name is None:
        export_folder_name, _ = derive_output_names(prob_folder_name)

    export_folder = scene_root / export_folder_name

    raw_particle_csv = export_folder / "particle_statistics.csv"
    raw_summary_csv = export_folder / "summary.csv"

    corrected_particle_csv = export_folder / "particle_statistics_masked_corrected.csv"
    corrected_summary_csv = export_folder / "summary_masked_corrected.csv"

    if use_cached and corrected_particle_csv.exists() and corrected_summary_csv.exists():
        particles_df = pd.read_csv(corrected_particle_csv)
        summary_df = pd.read_csv(corrected_summary_csv)

        if len(summary_df) != 1:
            raise ValueError(f"Expected one row in {corrected_summary_csv}")

        return particles_df, summary_df.iloc[0].to_dict()

    if not raw_particle_csv.exists():
        raise FileNotFoundError(f"Missing {raw_particle_csv}")
    if not raw_summary_csv.exists():
        raise FileNotFoundError(f"Missing {raw_summary_csv}")
    if not stitching_csv.exists():
        raise FileNotFoundError(f"Missing stitching CSV: {stitching_csv}")

    particles_df = pd.read_csv(raw_particle_csv)
    summary_df = pd.read_csv(raw_summary_csv)

    if len(summary_df) != 1:
        raise ValueError(f"Expected one row in {raw_summary_csv}")

    stitching_options = scene_cfg.get(
        "stitching_options",
        raw_cfg.get("stitching_options", {}) or {},
    )

    boundaries = get_scene_boundaries(
        scene_root=scene_root,
        prob_folder_name=prob_folder_name,
        stitching_csv=stitching_csv,
        stitching_options=stitching_options,
    )

    before = len(particles_df)

    particles_df = filter_particles_to_sample_boundary(
        particles_df=particles_df,
        boundaries=boundaries,
        buffer_px=0,
    )

    after = len(particles_df)

    corrected_summary = make_corrected_summary(
        original_summary_row=summary_df.iloc[0].to_dict(),
        particles_df=particles_df,
        boundaries=boundaries,
        pixel_size_um=pixel_size_um,
    )

    if write_if_missing:
        particles_df.to_csv(corrected_particle_csv, index=False)
        pd.DataFrame([corrected_summary]).to_csv(corrected_summary_csv, index=False)

    print(f"{scene_root}: corrected particles {before} -> {after}")

    return particles_df, corrected_summary


def load_all_groups(raw_cfg):
    group_particles = []
    group_summaries = []

    for group_cfg in raw_cfg["groups"]:
        group_label = group_cfg["label"]
        scenes = group_cfg.get("scenes", [])

        print(f"\n=== Loading group: {group_label} ({len(scenes)} scene(s)) ===", flush=True)

        for i, scene_cfg in enumerate(scenes, start=1):
            scene_root = scene_cfg["scene_root"]
            print(f"Loading {group_label} scene {i}: {scene_root}", flush=True)

            particles_df, summary_row = load_or_create_corrected_scene(scene_cfg, raw_cfg)

            print(
                f"Loaded {group_label} scene {i}: "
                f"{len(particles_df):,} particles",
                flush=True,
            )

            particles_df = particles_df.copy()
            particles_df["group_label"] = group_label
            particles_df["scene_index"] = i
            particles_df["scene_root"] = str(scene_root)

            summary_row = dict(summary_row)
            summary_row["group_label"] = group_label
            summary_row["scene_index"] = i
            summary_row["scene_root"] = str(scene_root)

            group_particles.append(particles_df)
            group_summaries.append(summary_row)

    if group_particles:
        print("\nCombining particle tables...", flush=True)
        all_particles = pd.concat(group_particles, ignore_index=True)
        print(f"Combined particle table: {len(all_particles):,} particles", flush=True)
    else:
        all_particles = pd.DataFrame()
        print("\nNo particle tables loaded.", flush=True)

    summaries = pd.DataFrame(group_summaries)
    print(f"Combined summaries table: {len(summaries):,} scene(s)", flush=True)

    return all_particles, summaries

def get_scene_area_fraction_values(all_particles, summaries, raw_cfg, group_label, class_name):
    pixel_size_um = float(raw_cfg["pixel_size_um"])
    summary_col = f"{class_name}_area_fraction"

    group_summaries = summaries[summaries["group_label"] == group_label]
    vals = []

    for _, summary_row in group_summaries.iterrows():
        if summary_col in summaries.columns and pd.notna(summary_row.get(summary_col, np.nan)):
            vals.append(100.0 * float(summary_row[summary_col]))
            continue

        scene_index = summary_row["scene_index"]
        sample_pixels = float(summary_row.get("sample_pixels", np.nan))

        if not np.isfinite(sample_pixels) or sample_pixels <= 0:
            continue

        sub = all_particles[
            (all_particles["group_label"] == group_label)
            & (all_particles["scene_index"] == scene_index)
            & (all_particles["class_name"] == class_name)
        ]

        if "area_px" in sub.columns:
            phase_area_px = pd.to_numeric(sub["area_px"], errors="coerce").sum()
        elif "area_um2" in sub.columns:
            phase_area_px = (
                pd.to_numeric(sub["area_um2"], errors="coerce").sum()
                / pixel_size_um ** 2
            )
        else:
            phase_area_px = 0.0

        vals.append(100.0 * phase_area_px / sample_pixels)

    return np.asarray(vals, dtype=float)

def save_area_fraction_barcharts_per_phase(all_particles, summaries, raw_cfg):
    outdir = Path(raw_cfg["output_folder"])
    group_order = [g["label"] for g in raw_cfg["groups"]]

    for phase_cfg in raw_cfg.get("phase_comparisons", []):
        plot_label = phase_cfg["plot_label"]
        class_map = phase_cfg["classes"]

        plot_groups = [g for g in group_order if g in class_map]
        x_positions = get_grouped_x_positions(raw_cfg, plot_groups, gap=0.35)

        means = []
        colors = []
        scene_values_by_group = []

        for i, group_label in enumerate(plot_groups):
            class_name = class_map[group_label]

            vals = get_scene_area_fraction_values(
                all_particles=all_particles,
                summaries=summaries,
                raw_cfg=raw_cfg,
                group_label=group_label,
                class_name=class_name,
            )

            vals = vals[np.isfinite(vals)]
            scene_values_by_group.append(vals)

            if len(vals) > 0:
                means.append(float(np.mean(vals)))
            else:
                means.append(np.nan)

            colors.append(get_family_color(raw_cfg, group_label, i))

        fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(plot_groups)), 6))

        if not plot_groups:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.axis("off")
        else:
            ax.bar(
                x_positions,
                means,
                width=1.0,
                color=colors,
                edgecolor="black",
                alpha=0.75,
            )

            ax.set_xticks(x_positions)
            ax.set_xticklabels(plot_groups, rotation=45, ha="right")
            ax.set_ylabel("Area Fraction (%)")
            ax.set_xlabel("")
            ax.set_ylim(bottom=0)

        ax.set_title(f"{plot_label}: Area Fraction")
        fig.tight_layout()

        outpath = outdir / f"bar_area_fraction_{safe_name(plot_label)}.png"
        fig.savefig(outpath, dpi=200)
        plt.close(fig)

def get_shape_filtered_particles(particles_df, raw_cfg):
    exclude = bool(raw_cfg.get("exclude_border_touching_for_shape_metrics", True))

    if not exclude:
        return particles_df.copy()

    if "touches_global_border" not in particles_df.columns:
        print("Warning: touches_global_border missing; not filtering border-touching particles.")
        return particles_df.copy()

    return particles_df[~particles_df["touches_global_border"].astype(bool)].copy()

def save_metric_boxplot_per_phase(all_particles, raw_cfg, metric_col, ylabel, filename_prefix):
    outdir = Path(raw_cfg["output_folder"])
    group_order = [g["label"] for g in raw_cfg["groups"]]

    shape_df = get_shape_filtered_particles(all_particles, raw_cfg)

    if metric_col not in shape_df.columns:
        print(f"Skipping {metric_col}: column not found.")
        return

    for phase_cfg in raw_cfg.get("phase_comparisons", []):
        plot_label = phase_cfg["plot_label"]
        class_map = phase_cfg["classes"]

        plot_groups = [g for g in group_order if g in class_map]
        x_positions = get_grouped_x_positions(raw_cfg, plot_groups)

        data = []
        data_positions = []
        data_colors = []

        for i, group_label in enumerate(plot_groups):
            class_name = class_map[group_label]

            sub = shape_df[
                (shape_df["group_label"] == group_label)
                & (shape_df["class_name"] == class_name)
            ]

            vals = pd.to_numeric(sub[metric_col], errors="coerce").dropna().to_numpy()

            if len(vals) > 0:
                data.append(vals)
                data_positions.append(x_positions[i])
                data_colors.append(get_family_color(raw_cfg, group_label, i))

        fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(plot_groups)), 6))

        if not data:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.axis("off")
        else:
            bp = ax.boxplot(
                data,
                positions=data_positions,
                widths=0.55,
                patch_artist=True,
                showfliers=False,
            )

            for patch, color in zip(bp["boxes"], data_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.65)
                patch.set_edgecolor("black")

            for key in ["whiskers", "caps", "medians"]:
                for item in bp[key]:
                    item.set_color("black")
                    item.set_linewidth(1.2)

            ax.set_xticks(x_positions)
            ax.set_xticklabels(plot_groups, rotation=45, ha="right")

            ax.set_ylabel(ylabel)
            ax.set_xlabel("")

        ax.set_title(f"{plot_label}: {ylabel}")
        fig.tight_layout()

        outpath = outdir / f"{filename_prefix}_{safe_name(plot_label)}.png"
        fig.savefig(outpath, dpi=200)
        plt.close(fig)

def save_metric_violinplot_per_phase(all_particles, raw_cfg, metric_col, ylabel, filename_prefix):
    outdir = Path(raw_cfg["output_folder"])
    group_order = [g["label"] for g in raw_cfg["groups"]]

    shape_df = get_shape_filtered_particles(all_particles, raw_cfg)

    if metric_col not in shape_df.columns:
        print(f"Skipping {metric_col}: column not found.")
        return

    for phase_cfg in raw_cfg.get("phase_comparisons", []):
        plot_label = phase_cfg["plot_label"]
        class_map = phase_cfg["classes"]

        plot_groups = [g for g in group_order if g in class_map]
        x_positions = get_grouped_x_positions(raw_cfg, plot_groups)

        data = []
        data_positions = []
        data_colors = []

        for i, group_label in enumerate(plot_groups):
            class_name = class_map[group_label]

            sub = shape_df[
                (shape_df["group_label"] == group_label)
                & (shape_df["class_name"] == class_name)
            ]

            vals = pd.to_numeric(sub[metric_col], errors="coerce").dropna().to_numpy()

            if len(vals) > 0:
                data.append(vals)
                data_positions.append(x_positions[i])
                data_colors.append(get_family_color(raw_cfg, group_label, i))

        fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(plot_groups)), 6))

        if not data:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.axis("off")
        else:
            vp = ax.violinplot(
                data,
                positions=data_positions,
                widths=0.75,
                showmeans=False,
                showmedians=True,
                showextrema=True,
            )

            for body, color in zip(vp["bodies"], data_colors):
                body.set_facecolor(color)
                body.set_edgecolor("black")
                body.set_alpha(0.65)

            for key in ["cmedians", "cmins", "cmaxes", "cbars"]:
                if key in vp:
                    vp[key].set_color("black")
                    vp[key].set_linewidth(1.2)

            ax.set_xticks(x_positions)
            ax.set_xticklabels(plot_groups, rotation=45, ha="right")

            ax.set_ylabel(ylabel)
            ax.set_xlabel("")

        ax.set_title(f"{plot_label}: {ylabel}")
        fig.tight_layout()

        outpath = outdir / f"{filename_prefix}_{safe_name(plot_label)}.png"
        fig.savefig(outpath, dpi=200)
        plt.close(fig)

def determine_area_fraction_phases(all_particles, raw_cfg):
    area_cfg = raw_cfg.get("area_fraction", {}) or {}
    phases = area_cfg.get("phases", "auto")

    if phases == "auto":
        if all_particles.empty or "class_name" not in all_particles.columns:
            return []
        return sorted(all_particles["class_name"].dropna().unique())

    return list(phases)


def save_area_fraction_stacked_bar(all_particles, summaries, raw_cfg):
    outdir = Path(raw_cfg["output_folder"])
    group_order = [g["label"] for g in raw_cfg["groups"]]
    pixel_size_um = float(raw_cfg["pixel_size_um"])

    area_cfg = raw_cfg.get("area_fraction", {}) or {}
    include_other = bool(area_cfg.get("include_other", True))

    phases = determine_area_fraction_phases(all_particles, raw_cfg)

    # Force these summary-based categories into the stacked bar if available.
    extra_summary_phases = []

    if "Al Matrix_area_fraction" in summaries.columns:
        extra_summary_phases.append("Al Matrix")

    if (
        "Uncertain_area_fraction" in summaries.columns
        or "fraction_uncertain_in_sample" in summaries.columns
        or "uncertain_pixels" in summaries.columns
    ):
        extra_summary_phases.append("Uncertain")

    for p in extra_summary_phases:
        if p not in phases:
            phases.append(p)

    rows = []

    for group_label in group_order:
        group_particles = all_particles[all_particles["group_label"] == group_label]
        group_summaries = summaries[summaries["group_label"] == group_label]

        sample_area_px = pd.to_numeric(
            group_summaries["sample_pixels"],
            errors="coerce"
        ).sum()

        row = {"Group": group_label}
        used_pct = 0.0

        for phase in phases:
            pct = 0.0
            summary_col = f"{phase}_area_fraction"

            # Important: handle Uncertain first.
            # Some groups may have Uncertain_area_fraction as NaN, while valid
            # fraction_uncertain_in_sample exists. The general summary_col branch
            # would otherwise block the fallback.
            if phase == "Uncertain":
                weights = pd.to_numeric(
                    group_summaries["sample_pixels"],
                    errors="coerce"
                )

                pct_set = False

                # 1. Use Uncertain_area_fraction only if valid for this group.
                if summary_col in group_summaries.columns:
                    frac = pd.to_numeric(
                        group_summaries[summary_col],
                        errors="coerce"
                    )

                    valid = frac.notna() & weights.notna()

                    if valid.any() and weights[valid].sum() > 0:
                        pct = 100.0 * (
                            frac[valid] * weights[valid]
                        ).sum() / weights[valid].sum()
                        pct_set = True

                # 2. Fall back to fraction_uncertain_in_sample.
                if (
                    not pct_set
                    and "fraction_uncertain_in_sample" in group_summaries.columns
                ):
                    frac = pd.to_numeric(
                        group_summaries["fraction_uncertain_in_sample"],
                        errors="coerce"
                    )

                    valid = frac.notna() & weights.notna()

                    if valid.any() and weights[valid].sum() > 0:
                        pct = 100.0 * (
                            frac[valid] * weights[valid]
                        ).sum() / weights[valid].sum()
                        pct_set = True

                # 3. Final fallback: uncertain_pixels / sample_pixels.
                if (
                    not pct_set
                    and "uncertain_pixels" in group_summaries.columns
                    and "sample_pixels" in group_summaries.columns
                ):
                    uncertain_px = pd.to_numeric(
                        group_summaries["uncertain_pixels"],
                        errors="coerce"
                    ).sum()

                    sample_px = pd.to_numeric(
                        group_summaries["sample_pixels"],
                        errors="coerce"
                    ).sum()

                    if sample_px > 0:
                        pct = 100.0 * uncertain_px / sample_px
                        pct_set = True

            elif summary_col in group_summaries.columns:
                frac = pd.to_numeric(group_summaries[summary_col], errors="coerce")
                weights = pd.to_numeric(group_summaries["sample_pixels"], errors="coerce")

                valid = frac.notna() & weights.notna()

                if valid.any() and weights[valid].sum() > 0:
                    pct = 100.0 * (
                        frac[valid] * weights[valid]
                    ).sum() / weights[valid].sum()

            else:
                # Fallback: compute from particle table.
                sub = group_particles[group_particles["class_name"] == phase]

                if "area_px" in sub.columns:
                    phase_area_px = pd.to_numeric(
                        sub["area_px"],
                        errors="coerce"
                    ).sum()
                elif "area_um2" in sub.columns:
                    phase_area_px = (
                        pd.to_numeric(sub["area_um2"], errors="coerce").sum()
                        / pixel_size_um ** 2
                    )
                else:
                    phase_area_px = 0.0

                pct = 100.0 * phase_area_px / sample_area_px if sample_area_px > 0 else 0.0

            row[phase] = pct
            used_pct += pct

        if include_other:
            row["Other"] = max(0.0, 100.0 - used_pct)

        rows.append(row)

    plot_df = pd.DataFrame(rows).set_index("Group")

    print("\nArea fraction plot table:")
    print(plot_df.to_string())

    print("\nArea fraction row totals:")
    print(plot_df.sum(axis=1).to_string())

    preferred_order = [
        "Al Matrix",
        "Pure Ti",
        "B4C",
        "TiAl3",
        "Dark GB Phases",
        "Porosity",
        "Other",
        "Uncertain",
    ]

    stack_order = [
        phase for phase in preferred_order
        if phase in plot_df.columns
    ]

    # Include any unexpected columns at the end.
    for phase in plot_df.columns:
        if phase not in stack_order:
            stack_order.append(phase)

    used_phase_pct = plot_df[
        [p for p in stack_order if p not in ["Al Matrix", "Other"]]
    ].sum(axis=1).max() if stack_order else 0.0

    top_visible = max(float(used_phase_pct), 1.0)
    upper_ylim_span = top_visible * 1.25
    lower_top = max(0.0, 100.0 - upper_ylim_span)

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(max(7, 1.6 * len(group_order)), 6),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )

    axes = [ax_top, ax_bottom]
    x = np.arange(len(plot_df))
    width = 0.65

    special_colors = {
        "Other": (240, 225, 190),
    }

    for ax in axes:
        bottom = np.zeros(len(plot_df), dtype=float)

        for i, phase in enumerate(stack_order):
            vals = plot_df[phase].to_numpy()

            if phase in special_colors:
                color = rgb01(special_colors[phase])
            else:
                color = rgb01(get_phase_color(raw_cfg, phase, i))

            label = get_display_name(raw_cfg, phase)

            ax.bar(
                x,
                vals,
                width=width,
                bottom=bottom,
                color=color,
                edgecolor="black",
                label=label,
            )

            bottom += vals

    ax_top.set_ylim(lower_top, 100.0)
    ax_bottom.set_ylim(0.0, min(15.0, max(1.0, upper_ylim_span)))

    ax_top.spines["bottom"].set_visible(False)
    ax_bottom.spines["top"].set_visible(False)
    ax_top.tick_params(labelbottom=False)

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

    ax_bottom.set_xticks(x)
    ax_bottom.set_xticklabels(plot_df.index, rotation=45, ha="right")

    ax_top.set_ylabel("")
    ax_bottom.set_ylabel("")
    fig.supylabel("Area Fraction (%)", x=0.02)
    ax_top.set_title("Phase Area Fractions")

    handles, labels = ax_top.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax_top.legend(
        by_label.values(),
        by_label.keys(),
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
    )

    fig.subplots_adjust(left=0.12, right=0.72, hspace=0.05)
    fig.savefig(
        outdir / "stacked_bar_area_fraction_comparison_broken_y.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

def save_confidence_stacked_bar(summaries, raw_cfg):
    outdir = Path(raw_cfg["output_folder"])
    group_order = [g["label"] for g in raw_cfg["groups"]]

    rows = []

    for group_label in group_order:
        sub = summaries[summaries["group_label"] == group_label]

        confident = pd.to_numeric(sub.get("confident_pixels", 0), errors="coerce").sum()
        uncertain = pd.to_numeric(sub.get("uncertain_pixels", 0), errors="coerce").sum()

        total = confident + uncertain

        if total > 0:
            confident_pct = 100.0 * confident / total
            uncertain_pct = 100.0 * uncertain / total
        else:
            confident_pct = 0.0
            uncertain_pct = 0.0

        rows.append({
            "Group": group_label,
            "Confident": confident_pct,
            "Unconfident": uncertain_pct,
        })

    plot_df = pd.DataFrame(rows).set_index("Group")

    max_unconfident = float(plot_df["Unconfident"].max()) if len(plot_df) > 0 else 0.0

    zoom_span = max(5.0, max_unconfident * 2.0)
    lower_top = max(0.0, 100.0 - zoom_span)
    bottom_top = min(15.0, max(1.0, zoom_span))

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(max(6, 1.5 * len(group_order)), 5.5),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )

    x = np.arange(len(plot_df))
    width = 0.65

    for ax in [ax_top, ax_bottom]:
        ax.bar(
            x,
            plot_df["Confident"].to_numpy(),
            width=width,
            color="tab:green",
            edgecolor="black",
            label="Confident",
        )

        ax.bar(
            x,
            plot_df["Unconfident"].to_numpy(),
            width=width,
            bottom=plot_df["Confident"].to_numpy(),
            color="tab:red",
            edgecolor="black",
            label="Unconfident",
        )

    ax_top.set_ylim(lower_top, 100.0)
    ax_bottom.set_ylim(0.0, bottom_top)

    ax_top.spines["bottom"].set_visible(False)
    ax_bottom.spines["top"].set_visible(False)
    ax_top.tick_params(labelbottom=False)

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

    ax_bottom.set_xticks(x)
    ax_bottom.set_xticklabels(plot_df.index, rotation=45, ha="right")

    ax_top.set_ylabel("")
    ax_bottom.set_ylabel("")
    fig.supylabel("Pixels (%)", x=0.02)
    ax_top.set_title("Confidence Rating")

    handles, labels = ax_top.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax_top.legend(by_label.values(), by_label.keys(), loc="best")

    fig.subplots_adjust(left=0.12, right=0.82, hspace=0.05)
    fig.savefig(
        outdir / "stacked_bar_confidence_comparison_broken_y.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config",
        nargs="?",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to comparison YAML.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    raw_cfg = load_yaml_config(config_path)

    outdir = Path(raw_cfg["output_folder"])
    ensure_dir(outdir)

    all_particles, summaries = load_all_groups(raw_cfg)

    summaries.to_csv(outdir / "comparison_scene_summaries.csv", index=False)
    print("\nSummary uncertainty columns:")
    cols = [
        "group_label",
        "scene_index",
        "fraction_uncertain_in_sample",
        "uncertain_pixels",
        "sample_pixels",
    ]
    existing_cols = [c for c in cols if c in summaries.columns]
    print(summaries[existing_cols].to_string(index=False))
    all_particles.to_csv(outdir / "comparison_all_particles.csv", index=False)

    plots = raw_cfg.get("plots", {}) or {}

    if plots.get("make_eqdiam_boxplots_per_phase", True):
        save_metric_boxplot_per_phase(
            all_particles=all_particles,
            raw_cfg=raw_cfg,
            metric_col="equivalent_diameter_um",
            ylabel=r"Equivalent Diameter ($\mu m$)",
            filename_prefix="boxplot_eqdiam",
        )

    if plots.get("make_eqdiam_violinplots_per_phase", True):
        save_metric_violinplot_per_phase(
            all_particles=all_particles,
            raw_cfg=raw_cfg,
            metric_col="equivalent_diameter_um",
            ylabel=r"Equivalent Diameter ($\mu m$)",
            filename_prefix="violin_eqdiam",
        )

    if plots.get("make_eqdiam_histline_per_phase", False):
        save_metric_histline_per_phase(
            all_particles=all_particles,
            raw_cfg=raw_cfg,
            metric_col="equivalent_diameter_um",
            xlabel=r"Equivalent Diameter ($\mu m$)",
            filename_prefix="histline_eqdiam",
            bins=30,
        )

    if plots.get("make_aspect_ratio_boxplots_per_phase", True):
        save_metric_boxplot_per_phase(
            all_particles=all_particles,
            raw_cfg=raw_cfg,
            metric_col="aspect_ratio",
            ylabel="Aspect Ratio",
            filename_prefix="boxplot_aspect_ratio",
        )

    if plots.get("make_aspect_ratio_violinplots_per_phase", True):
        save_metric_violinplot_per_phase(
            all_particles=all_particles,
            raw_cfg=raw_cfg,
            metric_col="aspect_ratio",
            ylabel="Aspect Ratio",
            filename_prefix="violin_aspect_ratio",
        )

    if plots.get("make_aspect_ratio_histline_per_phase", False):
        save_metric_histline_per_phase(
            all_particles=all_particles,
            raw_cfg=raw_cfg,
            metric_col="aspect_ratio",
            xlabel="Aspect Ratio",
            filename_prefix="histline_aspect_ratio",
            bins=30,
        )

    if plots.get("make_area_fraction_stacked_bar", True):
        save_area_fraction_stacked_bar(
            all_particles=all_particles,
            summaries=summaries,
            raw_cfg=raw_cfg,
        )

    if plots.get("make_area_fraction_barcharts_per_phase", False):
        save_area_fraction_barcharts_per_phase(
            all_particles=all_particles,
            summaries=summaries,
            raw_cfg=raw_cfg,
        )

    if plots.get("make_confidence_stacked_bar", True):
        save_confidence_stacked_bar(
            summaries=summaries,
            raw_cfg=raw_cfg,
        )

    print(f"Comparison plots saved to: {outdir}")

if __name__ == "__main__":
    main()