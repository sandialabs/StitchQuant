import time
import csv
import re
from pathlib import Path

import cv2

import numpy as np
import pandas as pd
import tifffile as tiff

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from scipy.spatial import cKDTree
from skimage.measure import label, regionprops
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_SCRIPTS_DIR = SCRIPT_DIR.parent
MISC_SCRIPTS_DIR = PYTHON_SCRIPTS_DIR / "5 - Miscellaneous Scripts"

if str(MISC_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(MISC_SCRIPTS_DIR))

from segmentation_common import (
    AnalysisConfig,
    ensure_dir,
    format_seconds,
    timed_message,
    load_yaml_config,
    build_config_from_yaml,
    print_defaults_report,
    save_defaults_report,
    save_user_settings_txt,
    setup_logger,
    get_effective_phases_of_interest,
    get_phase_color_map,
    get_display_name,
    find_single_positions_csv,
    load_positions,
    find_tile_files_by_index,
    load_probability_stack,
    load_mask,
    load_raw_image,
    contrast_adjust_grayscale,
    build_outer_stitched_boundary,
    save_boundaries_json,
    center_weight_map,
    compute_canvas_from_tiles,
    compute_confidence_margin_from_probs,
    touches_global_border,
    colorize_labels,
    colorize_labels_with_background,
    get_segmented_display_color_map,
    build_display_labels_with_uncertainty,
)

CONFIG_PATH = SCRIPT_DIR / "segmentation_analysis_yaml_multi_mosaics.yaml"
TEST_PROB_FOLDER_NAME = "Prob Maps Column Downselect"
EXTRACT_LOG_FILENAME = "extract_particles.log"

def parse_csv_bool(value, default=True):
    if value is None:
        return default

    s = str(value).strip().lower()

    if s in ["1", "true", "yes", "y"]:
        return True
    if s in ["0", "false", "no", "n"]:
        return False

    return default

def compute_affine_canvas_bounds(tile_records, tile_h, tile_w):
    all_x = []
    all_y = []

    for tile in tile_records:
        M = tile["M_tile_to_canvas"].astype(np.float32)

        corners = np.array([
            [0, 0, 1],
            [tile_w, 0, 1],
            [tile_w, tile_h, 1],
            [0, tile_h, 1],
        ], dtype=np.float32).T

        transformed = M @ corners

        all_x.extend(transformed[0, :].tolist())
        all_y.extend(transformed[1, :].tolist())

    min_x = int(np.floor(min(all_x)))
    min_y = int(np.floor(min(all_y)))
    max_x = int(np.ceil(max(all_x)))
    max_y = int(np.ceil(max(all_y)))

    out_w = max_x - min_x
    out_h = max_y - min_y

    return min_x, min_y, max_x, max_y, out_w, out_h

def derive_output_names(test_prob_folder_name):
    prefix = "Prob Maps"
    suffix = test_prob_folder_name[len(prefix):].strip() if test_prob_folder_name.startswith(prefix) else ""

    if suffix:
        output_folder_name = f"Particle Exports {suffix}"
        segmented_folder_name = f"Segmented Images {suffix}"
    else:
        output_folder_name = "Particle Exports"
        segmented_folder_name = "Segmented Images"

    return output_folder_name, segmented_folder_name

def detect_csv_delimiter(csv_path, csv_delimiter="auto"):
    if csv_delimiter != "auto":
        return csv_delimiter

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", "\t", ";"])
        return dialect.delimiter
    except csv.Error:
        if "\t" in sample:
            return "\t"
        return ","


def parse_tile_index_from_name(raw_name):
    raw_name = str(raw_name).strip()

    try:
        return int(float(raw_name))
    except ValueError:
        pass

    base = Path(raw_name).name
    stem = Path(base).stem

    match = re.search(r"tile[_-]?(\d+)", stem, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))

    match = re.search(r"(\d+)", stem)
    if match:
        return int(match.group(1))

    raise ValueError(f"Could not parse tile index from: {raw_name}")

def load_affine_stitching_csv(
    affine_csv_path,
    transform_prefix="tile_to_canvas",
    source_mosaic_filter=None
):
    """
    Load enhanced affine CSV from 3_mosaic_stitching.py.

    Returns a list of records instead of a dict so duplicate tile indices
    across C/A/B source mosaics are allowed.
    """
    affine_csv_path = Path(affine_csv_path)
    delimiter = detect_csv_delimiter(affine_csv_path)

    m00 = f"{transform_prefix}_m00"
    m01 = f"{transform_prefix}_m01"
    m02 = f"{transform_prefix}_m02"
    m10 = f"{transform_prefix}_m10"
    m11 = f"{transform_prefix}_m11"
    m12 = f"{transform_prefix}_m12"

    required = {
        "source_mosaic",
        "tile_filename",
        m00, m01, m02,
        m10, m11, m12,
        "out_width_px",
        "out_height_px",
        "downscale"
    }

    records = []

    with open(affine_csv_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        fieldnames = reader.fieldnames or []

        missing = required - set(fieldnames)
        if missing:
            raise ValueError(
                f"Affine CSV is missing required columns: {missing}\n"
                f"Available columns are: {fieldnames}"
            )

        for row_number, row in enumerate(reader, start=2):
            source_mosaic = row.get("source_mosaic", "").strip()

            if source_mosaic_filter:
                if source_mosaic != source_mosaic_filter:
                    continue

            tile_filename = row["tile_filename"].strip()
            idx = parse_tile_index_from_name(tile_filename)

            M = np.array([
                [float(row[m00]), float(row[m01]), float(row[m02])],
                [float(row[m10]), float(row[m11]), float(row[m12])]
            ], dtype=np.float32)

            records.append({
                "row_number": row_number,
                "index": idx,
                "source_mosaic": source_mosaic,
                "tile_filename": tile_filename,
                "tile_path": row.get("tile_path", "").strip(),
                "use_mask": parse_csv_bool(row.get("use_mask", "1"), default=True),
                "M_tile_to_canvas": M,
                "out_width_px": int(round(float(row["out_width_px"]))),
                "out_height_px": int(round(float(row["out_height_px"]))),
                "downscale": float(row["downscale"]),
            })

    if not records:
        raise RuntimeError(
            f"No affine records loaded from {affine_csv_path}. "
            f"Check source_mosaic_filter={source_mosaic_filter!r}."
        )

    return records


def get_ti_tial3_ring_settings(ctx):
    raw_yaml = ctx.get("raw_yaml", {})
    d = raw_yaml.get("ti_tial3_ring_handling", {})

    return {
        "enabled": bool(d.get("enabled", False)),
        "ti_phase": d.get("ti_phase", "Pure Ti"),
        "tial3_phase": d.get("tial3_phase", "TiAl3"),
        "ti_min_probability": float(d.get("ti_min_probability", 0.90)),
        "tial3_min_probability": float(d.get("tial3_min_probability", 0.80)),
        "probability_difference_uncertain": float(d.get("probability_difference_uncertain", 0.20)),
        "candidate_sum_probability": float(d.get("candidate_sum_probability", 0.50)),
        "display_color": d.get("display_color", [180, 0, 255]),
    }

OUTPUT_FOLDER_NAME, SEGMENTED_FOLDER_NAME = derive_output_names(TEST_PROB_FOLDER_NAME)


def save_confidence_heatmap(conf_margin, outpath, max_display_width=10000, max_display_height=10000):
    h, w = conf_margin.shape

    row_step = max(1, int(np.ceil(h / max_display_height)))
    col_step = max(1, int(np.ceil(w / max_display_width)))
    step = max(row_step, col_step)

    conf_small = conf_margin[::step, ::step]

    plt.figure(figsize=(10, 6))
    plt.imshow(conf_small, cmap="viridis")
    plt.colorbar(label="Confidence Margin")
    plt.title(f"Stitched Confidence Margin (downsampled {step}x)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def save_single_combined_on_raw_tile(raw_img, tile_particle_df, tile_name, outpath,
                                     mask, cfg, phases_of_interest,
                                     dx=50, dy=-50, draw_connector=True):
    display_img = contrast_adjust_grayscale(raw_img)

    if display_img.ndim == 2:
        display_rgb = np.stack([display_img, display_img, display_img], axis=-1)
    else:
        display_rgb = display_img.copy()

    display_rgb[~mask] = np.array([0, 255, 0], dtype=np.uint8)

    plt.figure(figsize=(8, 8))
    plt.imshow(display_rgb)
    plt.title(f"{tile_name} Original Tile with Particle IDs")
    plt.axis("off")

    h, w = display_rgb.shape[:2]

    for phase in phases_of_interest:
        phase_df = tile_particle_df[tile_particle_df["class_name"] == phase].copy()

        label_all = cfg.label_all_particles_by_phase.get(phase, False)
        label_thresh = cfg.label_below_area_um2_by_phase.get(phase, -np.inf)

        if not label_all:
            phase_df = phase_df[phase_df["area_um2"] < label_thresh].copy()

        for _, row in phase_df.iterrows():
            y = float(row["centroid_row"])
            x = float(row["centroid_col"])
            pid = int(row["particle_id"])

            tx = min(max(x + dx, 5), w - 5)
            ty = min(max(y + dy, 5), h - 5)

            color = np.array(cfg.class_colors_rgb[phase]) / 255.0

            if draw_connector:
                plt.plot([x, tx], [y, ty], color=color, linewidth=0.8, alpha=0.9)

            plt.text(
                tx, ty, f"{phase}_{pid}",
                color=color,
                fontsize=8,
                ha="center",
                va="center",
                bbox=dict(facecolor="black", alpha=0.50, edgecolor="none", pad=1)
            )

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def save_requested_masked_tile_images(tile_records, labels_mm, conf_margin_mm, global_particle_df,
                                      min_x, min_y, segmented_images, raw_files,
                                      phases_of_interest, cfg,
                                      ti_tial3_uncertain_mm=None,
                                      ti_tial3_uncertain_color=(180, 0, 255)):
    #raw_labeled_dir = segmented_images / "per_tile_raw_labeled_masked"
    segmented_dir = segmented_images / "per_tile_segmented_masked"

    ensure_dir(segmented_images)
    #ensure_dir(raw_labeled_dir)
    ensure_dir(segmented_dir)

    for tile in tile_records:
        idx = tile["index"]
        tile_name = f"tile_{idx:04d}"

        prob_stack = load_probability_stack(tile["prob_path"], len(cfg.class_names))
        _, h, w = prob_stack.shape

        gx = int(round(tile["x"])) - min_x
        gy = int(round(tile["y"])) - min_y

        tile_labels = np.array(labels_mm[gy:gy+h, gx:gx+w], dtype=np.uint8)
        mask = load_mask(tile["mask_path"])
        tile_conf = np.array(conf_margin_mm[gy:gy+h, gx:gx+w], dtype=np.float32)

        if ti_tial3_uncertain_mm is not None:
            tile_ti_tial3_uncertain = np.array(
                ti_tial3_uncertain_mm[gy:gy+h, gx:gx+w],
                dtype=np.uint8
            ) > 0
        else:
            tile_ti_tial3_uncertain = None

        if mask.shape != (h, w):
            raise ValueError(f"Inconsistent tile mask size for {tile_name}")

        if not global_particle_df.empty:
            df_tile = global_particle_df[
                (global_particle_df["centroid_row"] >= gy) &
                (global_particle_df["centroid_row"] < gy + h) &
                (global_particle_df["centroid_col"] >= gx) &
                (global_particle_df["centroid_col"] < gx + w)
            ].copy()

            df_tile["centroid_row"] = df_tile["centroid_row"] - gy
            df_tile["centroid_col"] = df_tile["centroid_col"] - gx
        else:
            df_tile = pd.DataFrame()

        if cfg.show_uncertain_in_segmented_images:
            tile_display_labels, _ = build_display_labels_with_uncertainty(
                labels_img=tile_labels,
                conf_margin_img=tile_conf,
                sample_mask=mask,
                threshold=cfg.uncertain_margin_threshold,
                uncertain_label_index=len(cfg.class_names)
            )
        else:
            tile_display_labels = tile_labels

        segmented_rgb = colorize_labels_with_background(
            tile_display_labels,
            mask,
            cfg,
            label_color_map=get_segmented_display_color_map(cfg)
        )

        if tile_ti_tial3_uncertain is not None:
            special_uncertain_mask = tile_ti_tial3_uncertain & mask
            segmented_rgb[special_uncertain_mask] = np.array(
                ti_tial3_uncertain_color,
                dtype=np.uint8
            )

        Image.fromarray(segmented_rgb).save(
            segmented_dir / f"{tile_name}_segmented_masked.png"
        )
        """
        raw_path = raw_files[idx]
        raw_img = load_raw_image(raw_path)

        save_single_combined_on_raw_tile(
            raw_img=raw_img,
            tile_particle_df=df_tile,
            tile_name=tile_name,
            outpath=raw_labeled_dir / f"{tile_name}_raw_labeled_masked.png",
            mask=mask,
            cfg=cfg,
            phases_of_interest=phases_of_interest,
            dx=cfg.label_dx,
            dy=cfg.label_dy,
            draw_connector=True
        )
        """

def save_per_tile_requested_outputs(tile_records, labels_mm, conf_margin_mm, global_particle_df,
                                    min_x, min_y, output_folder, raw_files,
                                    phases_of_interest, cfg):
    per_tile_root = output_folder / "per_tile_outputs"
    confidence_dir = per_tile_root / "confidence_plots"

    ensure_dir(per_tile_root)
    ensure_dir(confidence_dir)

    for tile in tile_records:
        idx = tile["index"]
        tile_name = f"tile_{idx:04d}"

        prob_stack = load_probability_stack(tile["prob_path"], len(cfg.class_names))
        _, h, w = prob_stack.shape

        gx = int(round(tile["x"])) - min_x
        gy = int(round(tile["y"])) - min_y

        tile_conf = np.array(conf_margin_mm[gy:gy+h, gx:gx+w], dtype=np.float32)
        mask = load_mask(tile["mask_path"])

        if mask.shape != (h, w):
            raise ValueError(f"Inconsistent tile mask size for {tile_name}")

        plt.figure(figsize=(6, 5))
        plt.imshow(tile_conf, cmap="viridis")
        plt.colorbar(label="Confidence Margin")
        plt.title(f"{tile_name} Confidence Margin")
        plt.tight_layout()
        plt.savefig(confidence_dir / f"{tile_name}_confidence.png", dpi=200)
        plt.close()

def setup_and_load_inputs(cfg, defaults_used, logger, raw_yaml):
    t0 = time.perf_counter()

    output_folder = cfg.scene_root / OUTPUT_FOLDER_NAME
    segmented_images = cfg.scene_root / SEGMENTED_FOLDER_NAME

    affine_settings = raw_yaml.get("affine_stitching", {})
    use_affine_stitching = bool(affine_settings.get("enabled", False))
    process_all_source_mosaics = bool(affine_settings.get("process_all_source_mosaics", False))

    ensure_dir(output_folder)
    ensure_dir(segmented_images)
    ensure_dir(cfg.working_dir)

    save_user_settings_txt(cfg, defaults_used, output_folder / "user_settings_used.txt")
    save_defaults_report(defaults_used, output_folder / "defaults_used.txt")

    effective_phases = get_effective_phases_of_interest(cfg)
    phase_color_map = get_phase_color_map(cfg, effective_phases)
    class_to_index = {name: i for i, name in enumerate(cfg.class_names)}

    if not use_affine_stitching:
        raise RuntimeError(
            "This combined top/middle/bottom workflow requires affine_stitching.enabled: true"
        )

    affine_csv_path = Path(affine_settings["affine_csv_path"])
    transform_prefix = affine_settings.get("transform_prefix", "tile_to_canvas")
    source_mosaic_filter = affine_settings.get("source_mosaic_filter", None)

    affine_records_all = load_affine_stitching_csv(
        affine_csv_path=affine_csv_path,
        transform_prefix=transform_prefix,
        source_mosaic_filter=source_mosaic_filter
    )

    first_affine = affine_records_all[0]
    out_w_from_affine = first_affine["out_width_px"]
    out_h_from_affine = first_affine["out_height_px"]
    affine_downscale = first_affine["downscale"]

    logger.info(f"Using affine CSV: {affine_csv_path}")
    logger.info(f"Affine output size: {out_w_from_affine} x {out_h_from_affine}")
    logger.info(f"Affine downscale: {affine_downscale}")
    logger.info(f"process_all_source_mosaics: {process_all_source_mosaics}")

    if (
        bool(affine_settings.get("pixel_size_um_is_original_tile_pixel", True))
        and transform_prefix != "tile_to_ref"
    ):
        old_pixel_size_um = cfg.pixel_size_um
        cfg.pixel_size_um = cfg.pixel_size_um / affine_downscale

        logger.info(
            f"Converted pixel_size_um from original tile scale to affine canvas scale: "
            f"{old_pixel_size_um} -> {cfg.pixel_size_um}"
        )

        area_scale = affine_downscale ** 2

        for phase in cfg.min_particle_area_px_by_phase:
            old_thresh = cfg.min_particle_area_px_by_phase[phase]
            new_thresh = max(1, int(round(old_thresh * area_scale)))
            cfg.min_particle_area_px_by_phase[phase] = new_thresh

            logger.info(
                f"Converted min_particle_area_px for {phase}: "
                f"{old_thresh} -> {new_thresh}"
            )

    if process_all_source_mosaics:
        scene_roots_by_source = affine_settings.get("scene_roots_by_source_mosaic", {})

        if not scene_roots_by_source:
            raise RuntimeError(
                "affine_stitching.process_all_source_mosaics is true, but "
                "scene_roots_by_source_mosaic is missing from YAML."
            )

        source_file_maps = {}

        for source_mosaic, scene_root_str in scene_roots_by_source.items():
            scene_root = Path(scene_root_str)

            prob_folder = scene_root / TEST_PROB_FOLDER_NAME
            mask_folder = scene_root / "Masked Tiles"
            raw_folder = scene_root / "tiles_nonblank"

            for d in [prob_folder, mask_folder, raw_folder]:
                if not d.exists():
                    raise FileNotFoundError(f"Required folder not found for {source_mosaic}: {d}")

            test_prob_files = find_tile_files_by_index(prob_folder, "tile_*_prob.tif")

            mask_png_files = find_tile_files_by_index(mask_folder, "tile_*_mask.png")
            mask_tif_files = find_tile_files_by_index(mask_folder, "tile_*_mask.tif")
            mask_tiff_files = find_tile_files_by_index(mask_folder, "tile_*_mask.tiff")

            raw_tif_files = find_tile_files_by_index(raw_folder, "tile_*.tif")
            raw_tiff_files = find_tile_files_by_index(raw_folder, "tile_*.tiff")
            raw_png_files = find_tile_files_by_index(raw_folder, "tile_*.png")

            mask_files = {}
            mask_files.update(mask_png_files)
            mask_files.update(mask_tif_files)
            mask_files.update(mask_tiff_files)

            raw_files = {}
            raw_files.update(raw_tif_files)
            raw_files.update(raw_tiff_files)
            raw_files.update(raw_png_files)

            source_file_maps[source_mosaic] = {
                "scene_root": scene_root,
                "prob_files": test_prob_files,
                "mask_files": mask_files,
                "raw_files": raw_files,
            }

            logger.info(
                f"{source_mosaic}: found "
                f"{len(test_prob_files)} prob files, "
                f"{len(mask_files)} mask files, "
                f"{len(raw_files)} raw files"
            )

        tile_records = []
        raw_files_combined = {}
        skipped_records = []

        for rec in affine_records_all:
            source_mosaic = rec["source_mosaic"]
            idx = rec["index"]

            if source_mosaic not in source_file_maps:
                skipped_records.append((source_mosaic, idx, "source_mosaic not in YAML scene_roots_by_source_mosaic"))
                continue

            file_map = source_file_maps[source_mosaic]

            if idx in cfg.omit_tile_indices:
                continue

            if idx not in file_map["prob_files"]:
                skipped_records.append((source_mosaic, idx, "missing probability map"))
                continue

            if idx not in file_map["mask_files"]:
                skipped_records.append((source_mosaic, idx, "missing mask"))
                continue

            if idx not in file_map["raw_files"]:
                skipped_records.append((source_mosaic, idx, "missing raw image"))
                continue

            tile_records.append({
                "index": idx,
                "source_mosaic": source_mosaic,
                "source_tile_key": f"{source_mosaic}|tile_{idx:04d}",
                "prob_path": file_map["prob_files"][idx],
                "mask_path": file_map["mask_files"][idx],
                "use_mask": rec.get("use_mask", True),
                "M_tile_to_canvas": rec["M_tile_to_canvas"],
                "tile_filename": rec.get("tile_filename", f"tile_{idx:04d}"),
            })

            raw_files_combined[(source_mosaic, idx)] = file_map["raw_files"][idx]

        if skipped_records:
            logger.warning(f"Skipped {len(skipped_records)} affine records.")
            for item in skipped_records[:30]:
                logger.warning(f"  skipped: {item}")

        raw_files = raw_files_combined

    else:
        # Single-source affine mode
        scene_root = cfg.scene_root

        prob_folder = scene_root / TEST_PROB_FOLDER_NAME
        mask_folder = scene_root / "Masked Tiles"
        raw_folder = scene_root / "tiles_nonblank"

        for d in [prob_folder, mask_folder, raw_folder]:
            if not d.exists():
                raise FileNotFoundError(f"Required folder not found: {d}")

        test_prob_files = find_tile_files_by_index(prob_folder, "tile_*_prob.tif")

        mask_png_files = find_tile_files_by_index(mask_folder, "tile_*_mask.png")
        mask_tif_files = find_tile_files_by_index(mask_folder, "tile_*_mask.tif")
        mask_tiff_files = find_tile_files_by_index(mask_folder, "tile_*_mask.tiff")

        raw_tif_files = find_tile_files_by_index(raw_folder, "tile_*.tif")
        raw_tiff_files = find_tile_files_by_index(raw_folder, "tile_*.tiff")
        raw_png_files = find_tile_files_by_index(raw_folder, "tile_*.png")

        mask_files = {}
        mask_files.update(mask_png_files)
        mask_files.update(mask_tif_files)
        mask_files.update(mask_tiff_files)

        raw_files = {}
        raw_files.update(raw_tif_files)
        raw_files.update(raw_tiff_files)
        raw_files.update(raw_png_files)

        affine_records_by_idx = {}

        for rec in affine_records_all:
            idx = rec["index"]
            if idx in affine_records_by_idx:
                raise RuntimeError(
                    f"Duplicate tile index {idx} found. "
                    f"Use process_all_source_mosaics: true or add source_mosaic_filter."
                )
            affine_records_by_idx[idx] = rec

        tile_records = []

        for idx in sorted(test_prob_files.keys()):
            if idx in cfg.omit_tile_indices:
                continue

            if idx not in affine_records_by_idx:
                raise RuntimeError(f"Tile {idx} not found in affine CSV.")
            if idx not in mask_files:
                raise RuntimeError(f"Tile {idx} missing mask file.")
            if idx not in raw_files:
                raise RuntimeError(f"Tile {idx} missing raw image.")

            rec = affine_records_by_idx[idx]

            tile_records.append({
                "index": idx,
                "source_mosaic": rec.get("source_mosaic", ""),
                "source_tile_key": f"{rec.get('source_mosaic', '')}|tile_{idx:04d}",
                "prob_path": test_prob_files[idx],
                "mask_path": mask_files[idx],
                "use_mask": rec.get("use_mask", True),
                "M_tile_to_canvas": rec["M_tile_to_canvas"],
                "tile_filename": rec.get("tile_filename", f"tile_{idx:04d}"),
            })

    if not tile_records:
        raise RuntimeError("No usable tile records found.")

    sample_prob = load_probability_stack(tile_records[0]["prob_path"], len(cfg.class_names))
    _, tile_h, tile_w = sample_prob.shape

    transform_prefix = affine_settings.get("transform_prefix", "tile_to_canvas")

    if transform_prefix == "tile_to_ref":
        min_x, min_y, max_x, max_y, out_w, out_h = compute_affine_canvas_bounds(
            tile_records=tile_records,
            tile_h=tile_h,
            tile_w=tile_w,
        )

        logger.info(
            f"Computed full-resolution affine canvas bounds from tile_to_ref: "
            f"min_x={min_x}, min_y={min_y}, max_x={max_x}, max_y={max_y}, "
            f"out_w={out_w}, out_h={out_h}"
        )

        # Shift all affine matrices so transformed coordinates land in the
        # nonnegative output canvas coordinate system.
        for tile in tile_records:
            M = tile["M_tile_to_canvas"].copy()
            M[0, 2] -= min_x
            M[1, 2] -= min_y
            tile["M_tile_to_canvas"] = M

    else:
        min_x = 0
        min_y = 0
        max_x = out_w_from_affine
        max_y = out_h_from_affine

        out_w = max_x - min_x
        out_h = max_y - min_y
        
    all_sample_boundaries = []
    included_sample_boundaries = []

    timed_message(
        logger,
        f"[setup] canvas: out_w={out_w}, out_h={out_h}, "
        f"tile_h={tile_h}, tile_w={tile_w}, selected_tiles={len(tile_records)}"
    )

    sources_present = sorted(set(t["source_mosaic"] for t in tile_records))
    logger.info(f"Sources included: {sources_present}")

    timed_message(logger, f"[setup] setup_and_load_inputs total: {format_seconds(time.perf_counter() - t0)}")

    return {
        "cfg": cfg,
        "effective_phases": effective_phases,
        "phase_color_map": phase_color_map,
        "class_to_index": class_to_index,
        "tile_records": tile_records,
        "raw_files": raw_files,
        "all_sample_boundaries": all_sample_boundaries,
        "included_sample_boundaries": included_sample_boundaries,
        "min_x": min_x,
        "min_y": min_y,
        "max_x": max_x,
        "max_y": max_y,
        "tile_h": tile_h,
        "tile_w": tile_w,
        "out_w": out_w,
        "out_h": out_h,
        "output_folder": output_folder,
        "segmented_images": segmented_images,
        "use_affine_stitching": True,
        "affine_downscale": affine_downscale,
        "affine_settings": affine_settings,
    }


def build_probability_mosaic(ctx, logger):
    t0 = time.perf_counter()

    cfg = ctx["cfg"]
    out_h = ctx["out_h"]
    out_w = ctx["out_w"]
    tile_h = ctx["tile_h"]
    tile_w = ctx["tile_w"]
    tile_records = ctx["tile_records"]

    prob_sum_path = cfg.working_dir / "prob_sum_float32.dat"
    weight_sum_path = cfg.working_dir / "weight_sum_float32.dat"
    sample_mask_path = cfg.working_dir / "sample_mask_uint8.dat"

    prob_sum_mm = np.memmap(prob_sum_path, dtype=np.float32, mode="w+", shape=(len(cfg.class_names), out_h, out_w))
    weight_sum_mm = np.memmap(weight_sum_path, dtype=np.float32, mode="w+", shape=(out_h, out_w))
    sample_mask_mm = np.memmap(sample_mask_path, dtype=np.uint8, mode="w+", shape=(out_h, out_w))

    prob_sum_mm[:] = 0
    weight_sum_mm[:] = 0
    sample_mask_mm[:] = 0

    tile_weight = center_weight_map(tile_h, tile_w, floor=cfg.edge_weight_floor)

    for i, tile in enumerate(tile_records, start=1):
        t_tile = time.perf_counter()

        prob_stack = load_probability_stack(tile["prob_path"], len(cfg.class_names))
        mask = load_mask(tile["mask_path"])

        if prob_stack.shape[1:] != (tile_h, tile_w):
            raise ValueError(f"Inconsistent tile probability size: {tile['prob_path'].name}")
        if mask.shape != (tile_h, tile_w):
            raise ValueError(f"Inconsistent tile mask size: {tile['mask_path'].name}")

        x0 = int(round(tile["x"])) - ctx["min_x"]
        y0 = int(round(tile["y"])) - ctx["min_y"]
        x1 = x0 + tile_w
        y1 = y0 + tile_h

        weighted_prob = prob_stack * tile_weight[None, :, :]

        prob_sum_mm[:, y0:y1, x0:x1] += weighted_prob
        weight_sum_mm[y0:y1, x0:x1] += tile_weight

        existing = sample_mask_mm[y0:y1, x0:x1]
        sample_mask_mm[y0:y1, x0:x1] = np.logical_or(existing > 0, mask).astype(np.uint8)

        timed_message(
            logger,
            f"[timing] mosaic tile {i}/{len(tile_records)} idx={tile['index']}: {format_seconds(time.perf_counter() - t_tile)}"
        )

    prob_sum_mm.flush()
    weight_sum_mm.flush()
    sample_mask_mm.flush()

    ctx["prob_sum_mm"] = prob_sum_mm
    ctx["weight_sum_mm"] = weight_sum_mm
    ctx["sample_mask_mm"] = sample_mask_mm

    timed_message(logger, f"[timing] build_probability_mosaic total: {format_seconds(time.perf_counter() - t0)}")
    return ctx

def compute_hard_seam_y_positions(tile_records, source_order, logger=None):
    source_bounds = {}

    for source in source_order:
        source_tiles = [t for t in tile_records if t["source_mosaic"] == source]
        if not source_tiles:
            raise RuntimeError(f"No tiles found for hard-seam source: {source}")

        source_bounds[source] = {
            "y_min": min(t["affine_y_min"] for t in source_tiles),
            "y_max": max(t["affine_y_max"] for t in source_tiles),
        }

    seam_y_values = []

    for lower_source, upper_source in zip(source_order[:-1], source_order[1:]):
        lower = source_bounds[lower_source]
        upper = source_bounds[upper_source]

        overlap_y0 = max(lower["y_min"], upper["y_min"])
        overlap_y1 = min(lower["y_max"], upper["y_max"])

        if overlap_y1 <= overlap_y0:
            seam_y = 0.5 * (lower["y_max"] + upper["y_min"])
            if logger is not None:
                logger.warning(
                    f"No vertical overlap for {lower_source} vs {upper_source}; "
                    f"using midpoint seam_y={seam_y:.2f}"
                )
        else:
            seam_y = 0.5 * (overlap_y0 + overlap_y1)

        seam_y_values.append(float(seam_y))

        if logger is not None:
            logger.info(
                f"Hard seam {lower_source} -> {upper_source}: "
                f"overlap_y0={overlap_y0:.2f}, overlap_y1={overlap_y1:.2f}, "
                f"seam_y={seam_y:.2f}"
            )

    return seam_y_values

def compute_labels_and_confidence_streamed(ctx, logger):
    t0 = time.perf_counter()

    cfg = ctx["cfg"]
    out_h = ctx["out_h"]
    out_w = ctx["out_w"]
    tile_records = ctx["tile_records"]
    use_affine_stitching = ctx.get("use_affine_stitching", False)

    if not use_affine_stitching:
        raise RuntimeError("Hard-seam workflow requires affine stitching.")

    affine_settings = ctx.get("affine_settings", {})
    overlap_mode = str(affine_settings.get("overlap_mode", "blend")).lower()

    hard_seam_enabled = overlap_mode == "hard_seam"
    source_order = list(affine_settings.get("source_order", []))

    labels_path = cfg.working_dir / "labels_uint8.dat"
    top_prob_path = cfg.working_dir / "top_prob_float32.dat"
    conf_margin_path = cfg.working_dir / "conf_margin_float32.dat"
    sample_mask_path = cfg.working_dir / "sample_mask_uint8.dat"
    ti_tial3_uncertain_path = cfg.working_dir / "ti_tial3_uncertain_uint8.dat"

    labels_mm = np.memmap(labels_path, dtype=np.uint8, mode="w+", shape=(out_h, out_w))
    top_prob_mm = np.memmap(top_prob_path, dtype=np.float32, mode="w+", shape=(out_h, out_w))
    conf_margin_mm = np.memmap(conf_margin_path, dtype=np.float32, mode="w+", shape=(out_h, out_w))
    sample_mask_mm = np.memmap(sample_mask_path, dtype=np.uint8, mode="w+", shape=(out_h, out_w))
    ti_tial3_uncertain_mm = np.memmap(ti_tial3_uncertain_path, dtype=np.uint8, mode="w+", shape=(out_h, out_w))

    labels_mm[:] = 0
    top_prob_mm[:] = 0
    conf_margin_mm[:] = 0
    sample_mask_mm[:] = 0
    ti_tial3_uncertain_mm[:] = 0

    ring_settings = get_ti_tial3_ring_settings(ctx)
    num_classes = len(cfg.class_names)

    default_tile_h = ctx["tile_h"]
    default_tile_w = ctx["tile_w"]

    # Precompute affine bounds.
    for tile in tile_records:
        M_full = tile["M_tile_to_canvas"].copy()

        corners = np.array([
            [0, 0, 1],
            [default_tile_w, 0, 1],
            [default_tile_w, default_tile_h, 1],
            [0, default_tile_h, 1]
        ], dtype=np.float32).T

        transformed = M_full @ corners

        tile["affine_y_min"] = float(transformed[1, :].min())
        tile["affine_y_max"] = float(transformed[1, :].max())
        tile["affine_x_min"] = float(transformed[0, :].min())
        tile["affine_x_max"] = float(transformed[0, :].max())

    if hard_seam_enabled:
        if not source_order:
            raise RuntimeError("overlap_mode is hard_seam but affine_stitching.source_order is missing.")

        missing_sources = sorted(set(t["source_mosaic"] for t in tile_records) - set(source_order))
        if missing_sources:
            raise RuntimeError(f"Sources missing from source_order: {missing_sources}")

        seam_y_values = compute_hard_seam_y_positions(tile_records, source_order, logger=logger)
        seam_y_values = np.array(seam_y_values, dtype=np.float32)

        logger.info(f"Using hard-seam overlap handling.")
        logger.info(f"Source order: {source_order}")
        logger.info(f"Seam y values: {seam_y_values.tolist()}")
    else:
        seam_y_values = np.array([], dtype=np.float32)
        logger.info("Using normal probability blending.")

    for chunk_i, y0 in enumerate(range(0, out_h, cfg.chunk_rows), start=1):
        t_chunk = time.perf_counter()
        y1 = min(y0 + cfg.chunk_rows, out_h)
        chunk_h = y1 - y0

        candidate_tiles = [
            tile for tile in tile_records
            if not (
                tile["affine_y_max"] <= y0 or
                tile["affine_y_min"] >= y1 or
                tile["affine_x_max"] <= 0 or
                tile["affine_x_min"] >= out_w
            )
        ]

        logger.info(
            f"[chunk {chunk_i}] rows {y0}:{y1}, "
            f"candidate tiles: {len(candidate_tiles)}/{len(tile_records)}"
        )

        if hard_seam_enabled:
            source_prob_sum = {
                src: np.zeros((num_classes, chunk_h, out_w), dtype=np.float32)
                for src in source_order
            }
            source_weight_sum = {
                src: np.zeros((chunk_h, out_w), dtype=np.float32)
                for src in source_order
            }
        else:
            prob_sum = np.zeros((num_classes, chunk_h, out_w), dtype=np.float32)
            weight_sum = np.zeros((chunk_h, out_w), dtype=np.float32)

        for tile in candidate_tiles:
            source = tile["source_mosaic"]

            prob_stack = load_probability_stack(tile["prob_path"], num_classes)
            _, tile_h, tile_w = prob_stack.shape

            if tile.get("use_mask", True):
                mask = load_mask(tile["mask_path"])
            else:
                mask = np.ones((tile_h, tile_w), dtype=bool)

            if mask.shape != (tile_h, tile_w):
                raise ValueError(f"Inconsistent tile mask size: {tile['mask_path'].name}")

            M_full = tile["M_tile_to_canvas"].copy()
            M_chunk = M_full.copy()
            M_chunk[1, 2] -= y0

            tile_weight = center_weight_map(tile_h, tile_w, floor=cfg.edge_weight_floor)
            effective_weight = tile_weight.astype(np.float32) * mask.astype(np.float32)

            warped_weight = cv2.warpAffine(
                effective_weight,
                M_chunk,
                (out_w, chunk_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )

            if hard_seam_enabled:
                target_prob_sum = source_prob_sum[source]
                target_weight_sum = source_weight_sum[source]
            else:
                target_prob_sum = prob_sum
                target_weight_sum = weight_sum

            for c in range(num_classes):
                weighted_prob = prob_stack[c].astype(np.float32) * effective_weight

                warped_prob = cv2.warpAffine(
                    weighted_prob,
                    M_chunk,
                    (out_w, chunk_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0
                )

                target_prob_sum[c] += warped_prob

            target_weight_sum += warped_weight

        if hard_seam_enabled:
            final_probs = np.zeros((num_classes, chunk_h, out_w), dtype=np.float32)
            selected_any = np.zeros((chunk_h, out_w), dtype=bool)

            global_y = np.arange(y0, y1, dtype=np.float32)
            preferred_idx_by_row = np.searchsorted(seam_y_values, global_y, side="right")
            preferred_idx_grid = preferred_idx_by_row[:, None]

            coverages = {
                src: source_weight_sum[src] > 1e-6
                for src in source_order
            }

            # Coverage-aware selection:
            # first use preferred source; if absent, use nearest available source.
            selected_masks = {}

            for dist in range(len(source_order)):
                for si, src in enumerate(source_order):
                    candidate = (
                        (~selected_any) &
                        (np.abs(preferred_idx_grid - si) == dist) &
                        coverages[src]
                    )

                    if np.any(candidate):
                        selected_masks[src] = selected_masks.get(src, np.zeros_like(selected_any)) | candidate
                        selected_any |= candidate

            for src in source_order:
                selected = selected_masks.get(src, None)
                if selected is None or not np.any(selected):
                    continue

                denom = source_weight_sum[src].copy()
                denom[denom == 0] = 1.0
                probs_src = source_prob_sum[src] / denom[None, :, :]

                final_probs[:, selected] = probs_src[:, selected]

            sample_mask_chunk = selected_any

        else:
            denom = weight_sum.copy()
            denom[denom == 0] = 1.0
            final_probs = prob_sum / denom[None, :, :]
            sample_mask_chunk = weight_sum > 1e-6

        labels_chunk, top_prob_chunk, conf_margin_chunk = compute_confidence_margin_from_probs(final_probs)

        ti_tial3_uncertain_chunk = np.zeros_like(labels_chunk, dtype=np.uint8)

        if ring_settings["enabled"]:
            ti_phase = ring_settings["ti_phase"]
            tial3_phase = ring_settings["tial3_phase"]

            if ti_phase in cfg.class_names and tial3_phase in cfg.class_names:
                ti_idx = cfg.class_names.index(ti_phase)
                tial3_idx = cfg.class_names.index(tial3_phase)

                p_ti = final_probs[ti_idx]
                p_tial3 = final_probs[tial3_idx]

                ti_tial3_candidate = (
                    (labels_chunk == ti_idx) |
                    (labels_chunk == tial3_idx) |
                    ((p_ti + p_tial3) >= ring_settings["candidate_sum_probability"])
                )

                close_ti_tial3 = (
                    np.abs(p_ti - p_tial3) <
                    ring_settings["probability_difference_uncertain"]
                )

                weak_ti_call = (
                    (labels_chunk == ti_idx) &
                    (p_ti < ring_settings["ti_min_probability"])
                )

                ti_possible = p_ti >= 0.25

                ti_tial3_uncertain_chunk = (
                    sample_mask_chunk &
                    ti_possible &
                    ti_tial3_candidate &
                    (close_ti_tial3 | weak_ti_call)
                ).astype(np.uint8)

        labels_mm[y0:y1, :] = labels_chunk
        top_prob_mm[y0:y1, :] = top_prob_chunk
        conf_margin_mm[y0:y1, :] = conf_margin_chunk
        sample_mask_mm[y0:y1, :] = sample_mask_chunk.astype(np.uint8)
        ti_tial3_uncertain_mm[y0:y1, :] = ti_tial3_uncertain_chunk

        labels_mm.flush()
        top_prob_mm.flush()
        conf_margin_mm.flush()
        sample_mask_mm.flush()
        ti_tial3_uncertain_mm.flush()

        timed_message(
            logger,
            f"[timing] streamed labels chunk {chunk_i}: rows {y0}:{y1}, "
            f"tiles used {len(candidate_tiles)}/{len(tile_records)} -> "
            f"{format_seconds(time.perf_counter() - t_chunk)}"
        )

    ctx["labels_mm"] = labels_mm
    ctx["top_prob_mm"] = top_prob_mm
    ctx["conf_margin_mm"] = conf_margin_mm
    ctx["sample_mask_mm"] = sample_mask_mm
    ctx["ti_tial3_uncertain_mm"] = ti_tial3_uncertain_mm

    timed_message(
        logger,
        f"[timing] compute_labels_and_confidence_streamed total: {format_seconds(time.perf_counter() - t0)}"
    )

    return ctx

def analyze_global_particles(class_mask, class_name, global_shape, pixel_size_um, min_particle_area_px, logger):
    t0 = time.perf_counter()
    labeled = label(class_mask, connectivity=2)
    timed_message(logger, f"[timing] {class_name}: initial labeling: {format_seconds(time.perf_counter() - t0)}")

    t1 = time.perf_counter()
    max_label = int(labeled.max())
    if max_label == 0:
        empty_df = pd.DataFrame()
        filtered = np.zeros_like(class_mask, dtype=bool)
        timed_message(logger, f"[timing] {class_name}: no particles found: {format_seconds(time.perf_counter() - t1)}")
        return empty_df, 0, 0.0, filtered, labeled

    counts = np.bincount(labeled.ravel())
    timed_message(logger, f"[timing] {class_name}: bincount: {format_seconds(time.perf_counter() - t1)}")

    t2 = time.perf_counter()
    keep = counts >= min_particle_area_px
    keep[0] = False
    kept_count = int(np.count_nonzero(keep))
    timed_message(
        logger,
        f"[timing] {class_name}: filter small particles: {format_seconds(time.perf_counter() - t2)} | kept labels={kept_count}"
    )

    t3 = time.perf_counter()
    filtered = keep[labeled]
    timed_message(logger, f"[timing] {class_name}: build filtered mask: {format_seconds(time.perf_counter() - t3)}")

    t4 = time.perf_counter()
    labeled[~filtered] = 0
    timed_message(logger, f"[timing] {class_name}: zero rejected labels: {format_seconds(time.perf_counter() - t4)}")

    t5 = time.perf_counter()
    props = regionprops(labeled)
    timed_message(logger, f"[timing] {class_name}: regionprops: {format_seconds(time.perf_counter() - t5)} | regions={len(props)}")

    t6 = time.perf_counter()
    rows = []
    total_area_px = 0.0
    area_um2_per_px2 = pixel_size_um ** 2

    for region in props:
        area_px = int(region.area)
        total_area_px += area_px

        cy, cx = region.centroid
        minr, minc, maxr, maxc = region.bbox

        perimeter_px = float(region.perimeter) if region.perimeter is not None else np.nan
        major_axis_px = float(region.axis_major_length) if region.axis_major_length is not None else np.nan
        minor_axis_px = float(region.axis_minor_length) if region.axis_minor_length is not None else np.nan

        circularity = float(4.0 * np.pi * area_px / (perimeter_px ** 2)) if perimeter_px > 0 else np.nan
        aspect_ratio = float(major_axis_px / minor_axis_px) if minor_axis_px and minor_axis_px > 0 else np.nan
        eq_diameter_um = float(np.sqrt(4.0 * (area_px * area_um2_per_px2) / np.pi))

        rows.append({
            "particle_id": int(region.label),
            "class_name": class_name,
            "area_px": area_px,
            "area_um2": area_px * area_um2_per_px2,
            "equivalent_diameter_um": eq_diameter_um,
            "circularity": circularity,
            "aspect_ratio": aspect_ratio,
            "perimeter_px": perimeter_px,
            "major_axis_length_px": major_axis_px,
            "minor_axis_length_px": minor_axis_px,
            "centroid_row": float(cy),
            "centroid_col": float(cx),
            "bbox_min_row": int(minr),
            "bbox_min_col": int(minc),
            "bbox_max_row": int(maxr),
            "bbox_max_col": int(maxc),
            "touches_global_border": bool(touches_global_border(region.bbox, global_shape)),
        })

    timed_message(logger, f"[timing] {class_name}: build rows: {format_seconds(time.perf_counter() - t6)}")

    t7 = time.perf_counter()
    df = pd.DataFrame(rows)
    timed_message(logger, f"[timing] {class_name}: dataframe creation: {format_seconds(time.perf_counter() - t7)}")
    timed_message(logger, f"[timing] {class_name}: total analyze_global_particles: {format_seconds(time.perf_counter() - t0)}")

    return df, len(rows), total_area_px, filtered, labeled


def build_particle_tile_membership(particles_df, tile_records, min_x, min_y, tile_h, tile_w, logger):
    t0 = time.perf_counter()

    if particles_df.empty:
        particles_df["primary_tile_index"] = pd.Series(dtype="Int64")
        particles_df["tile_indices"] = pd.Series(dtype="object")
        timed_message(logger, "[timing] tile membership: particles_df empty")
        return particles_df

    use_affine = "M_tile_to_canvas" in tile_records[0]

    rows = []

    if use_affine:
        tile_geom = []

        for tile in tile_records:
            idx = tile["index"]
            M = tile["M_tile_to_canvas"].astype(np.float32)

            M3 = np.eye(3, dtype=np.float32)
            M3[:2, :] = M
            M_inv = np.linalg.inv(M3)

            corners = np.array([
                [0, 0, 1],
                [tile_w, 0, 1],
                [tile_w, tile_h, 1],
                [0, tile_h, 1]
            ], dtype=np.float32).T

            transformed = M @ corners

            x_min = float(transformed[0, :].min())
            x_max = float(transformed[0, :].max())
            y_min = float(transformed[1, :].min())
            y_max = float(transformed[1, :].max())

            tile_geom.append({
                "index": idx,
                "M_inv": M_inv,
                "x_min": x_min,
                "x_max": x_max,
                "y_min": y_min,
                "y_max": y_max,
            })

        for i, (_, row) in enumerate(particles_df.iterrows(), start=1):
            cy = float(row["centroid_row"])
            cx = float(row["centroid_col"])

            bbox_min_row = float(row["bbox_min_row"])
            bbox_min_col = float(row["bbox_min_col"])
            bbox_max_row = float(row["bbox_max_row"])
            bbox_max_col = float(row["bbox_max_col"])

            primary_tile = None
            intersecting_tiles = []

            for geom in tile_geom:
                local = geom["M_inv"] @ np.array([cx, cy, 1.0], dtype=np.float32)
                lx = float(local[0])
                ly = float(local[1])

                inside_centroid = (0 <= lx < tile_w) and (0 <= ly < tile_h)

                if inside_centroid and primary_tile is None:
                    primary_tile = geom["index"]

                bbox_intersects_tile_bbox = not (
                    bbox_max_col <= geom["x_min"] or
                    bbox_min_col >= geom["x_max"] or
                    bbox_max_row <= geom["y_min"] or
                    bbox_min_row >= geom["y_max"]
                )

                if bbox_intersects_tile_bbox:
                    intersecting_tiles.append(geom["index"])

            rows.append({
                "primary_tile_index": primary_tile,
                "tile_indices": ";".join(str(i) for i in intersecting_tiles)
            })

            if i % 1000 == 0:
                timed_message(
                    logger,
                    f"[timing] affine tile membership progress: processed {i}/{len(particles_df)} particles in {format_seconds(time.perf_counter() - t0)}"
                )

    else:
        for i, (_, row) in enumerate(particles_df.iterrows(), start=1):
            cy = row["centroid_row"]
            cx = row["centroid_col"]

            bbox_min_row = row["bbox_min_row"]
            bbox_min_col = row["bbox_min_col"]
            bbox_max_row = row["bbox_max_row"]
            bbox_max_col = row["bbox_max_col"]

            primary_tile = None
            intersecting_tiles = []

            for tile in tile_records:
                idx = tile["index"]
                x0 = int(round(tile["x"])) - min_x
                y0 = int(round(tile["y"])) - min_y
                x1 = x0 + tile_w
                y1 = y0 + tile_h

                if (primary_tile is None) and (y0 <= cy < y1) and (x0 <= cx < x1):
                    primary_tile = idx

                intersects = not (
                    bbox_max_col <= x0 or
                    bbox_min_col >= x1 or
                    bbox_max_row <= y0 or
                    bbox_min_row >= y1
                )

                if intersects:
                    intersecting_tiles.append(idx)

            rows.append({
                "primary_tile_index": primary_tile,
                "tile_indices": ";".join(str(i) for i in intersecting_tiles)
            })

            if i % 1000 == 0:
                timed_message(
                    logger,
                    f"[timing] tile membership progress: processed {i}/{len(particles_df)} particles in {format_seconds(time.perf_counter() - t0)}"
                )

    assign_df = pd.DataFrame(rows)
    out = particles_df.reset_index(drop=True).copy()
    out["primary_tile_index"] = assign_df["primary_tile_index"]
    out["tile_indices"] = assign_df["tile_indices"]

    timed_message(logger, f"[timing] tile membership total: {format_seconds(time.perf_counter() - t0)}")
    return out

def add_nearest_neighbor_metrics(particles_df, pixel_size_um,
                                 exclude_border_for_mnn=True,
                                 exclude_border_for_cluster=True,
                                 cluster_threshold_um=5.0,
                                 logger=None):
    t0 = time.perf_counter()

    out = particles_df.copy()

    out["mnn_same_um"] = np.nan
    out["mnn_all_um"] = np.nan
    out["mnn_same_neighbor_index"] = np.nan
    out["mnn_all_neighbor_index"] = np.nan
    out["cluster_within_threshold_same"] = False

    if out.empty:
        timed_message(logger, "[timing] nearest-neighbor: particles_df empty")
        return out

    out = out.reset_index(drop=True)

    for class_name in sorted(out["class_name"].dropna().unique()):
        t_phase = time.perf_counter()
        class_mask = out["class_name"] == class_name
        class_df = out[class_mask].copy()

        if exclude_border_for_mnn or exclude_border_for_cluster:
            eligible = class_df[~class_df["touches_global_border"]].copy()
        else:
            eligible = class_df.copy()

        timed_message(
            logger,
            f"[timing] nearest-neighbor phase '{class_name}': total_particles={len(class_df)}, eligible={len(eligible)}"
        )

        if len(eligible) >= 2:
            t_tree = time.perf_counter()
            coords = eligible[["centroid_row", "centroid_col"]].to_numpy(dtype=float) * pixel_size_um
            tree = cKDTree(coords)
            dists, idxs = tree.query(coords, k=2)
            timed_message(
                logger,
                f"[timing] nearest-neighbor phase '{class_name}': kd-tree + query: {format_seconds(time.perf_counter() - t_tree)}"
            )

            nearest_dist = dists[:, 1]
            nearest_local_idx = idxs[:, 1]
            eligible_indices = eligible.index.to_numpy()
            nearest_global_idx = eligible_indices[nearest_local_idx]

            out.loc[eligible.index, "mnn_same_um"] = nearest_dist
            out.loc[eligible.index, "mnn_same_neighbor_index"] = nearest_global_idx

            threshold_flags = nearest_dist <= cluster_threshold_um
            out.loc[eligible.index, "cluster_within_threshold_same"] = threshold_flags

        timed_message(
            logger,
            f"[timing] nearest-neighbor phase '{class_name}': total: {format_seconds(time.perf_counter() - t_phase)}"
        )

    t_all = time.perf_counter()
    if exclude_border_for_mnn:
        eligible_all = out[~out["touches_global_border"]].copy()
    else:
        eligible_all = out.copy()

    timed_message(
        logger,
        f"[timing] nearest-neighbor all-particle: total_particles={len(out)}, eligible={len(eligible_all)}"
    )

    if len(eligible_all) >= 2:
        coords = eligible_all[["centroid_row", "centroid_col"]].to_numpy(dtype=float) * pixel_size_um
        tree = cKDTree(coords)
        dists, idxs = tree.query(coords, k=2)

        nearest_dist = dists[:, 1]
        nearest_local_idx = idxs[:, 1]
        eligible_indices = eligible_all.index.to_numpy()
        nearest_global_idx = eligible_indices[nearest_local_idx]

        out.loc[eligible_all.index, "mnn_all_um"] = nearest_dist
        out.loc[eligible_all.index, "mnn_all_neighbor_index"] = nearest_global_idx

    timed_message(logger, f"[timing] nearest-neighbor all-particle total: {format_seconds(time.perf_counter() - t_all)}")
    timed_message(logger, f"[timing] nearest-neighbor total: {format_seconds(time.perf_counter() - t0)}")
    return out


def analyze_particles_and_statistics(ctx, logger):
    t0 = time.perf_counter()

    cfg = ctx["cfg"]
    effective_phases = ctx["effective_phases"]
    class_to_index = ctx["class_to_index"]

    sample_mask = ctx["sample_mask_mm"] > 0
    conf_margin = ctx["conf_margin_mm"]
    labels_img = ctx["labels_mm"]

    ring_settings = get_ti_tial3_ring_settings(ctx)
    top_prob = ctx.get("top_prob_mm", None)
    ti_tial3_uncertain = ctx.get("ti_tial3_uncertain_mm", None)

    uncertain_mask = conf_margin < cfg.uncertain_margin_threshold

    if ring_settings["enabled"] and ti_tial3_uncertain is not None:
        uncertain_mask = uncertain_mask | (ti_tial3_uncertain > 0)

    valid_confident_mask = sample_mask & (~uncertain_mask)

    sample_pixels = int(np.sum(sample_mask))
    confident_pixels = int(np.sum(valid_confident_mask))
    uncertain_pixels = int(np.sum(sample_mask & uncertain_mask))

    timed_message(
        logger,
        f"[timing] analysis setup: sample_pixels={sample_pixels}, confident_pixels={confident_pixels}, uncertain_pixels={uncertain_pixels}"
    )

    phase_results = {}
    phase_particle_frames = []

    t_phase_total = time.perf_counter()
    for phase in effective_phases:
        t_phase = time.perf_counter()
        class_index = class_to_index[phase]

        phase_mask = (labels_img == class_index) & valid_confident_mask

        if ring_settings["enabled"] and top_prob is not None:
            if phase == ring_settings["ti_phase"]:
                phase_mask = phase_mask & (top_prob >= ring_settings["ti_min_probability"])

        phase_pixels = int(np.sum(phase_mask))
        timed_message(logger, f"[timing] phase '{phase}': confident phase pixels={phase_pixels}")

        phase_df, phase_count, total_phase_area_px, phase_filtered, phase_labeled = analyze_global_particles(
            phase_mask,
            class_name=phase,
            global_shape=labels_img.shape,
            pixel_size_um=cfg.pixel_size_um,
            min_particle_area_px=cfg.min_particle_area_px_by_phase[phase],
            logger=logger
        )

        keep_large_phase_images = cfg.save_stitched_outputs and (
            cfg.make_stitched_phase_mask_tif or cfg.make_stitched_phase_labeled_tif
        )

        phase_results[phase] = {
            "df": phase_df,
            "count": phase_count,
            "total_area_px": total_phase_area_px,
            "filtered_mask": phase_filtered if keep_large_phase_images else None,
            "labeled_img": phase_labeled if keep_large_phase_images else None,
        }

        if not phase_df.empty:
            phase_particle_frames.append(phase_df)

        del phase_mask
        if not keep_large_phase_images:
            del phase_filtered
            del phase_labeled

        timed_message(
            logger,
            f"[timing] phase '{phase}' total: {format_seconds(time.perf_counter() - t_phase)} | particle_count={phase_count}"
        )

    timed_message(logger, f"[timing] all phase analysis total: {format_seconds(time.perf_counter() - t_phase_total)}")

    t_concat = time.perf_counter()
    particles_df = (
        pd.concat(phase_particle_frames, ignore_index=True)
        if phase_particle_frames else
        pd.DataFrame()
    )
    timed_message(
        logger,
        f"[timing] particles dataframe concat: {format_seconds(time.perf_counter() - t_concat)} | total_particles={len(particles_df)}"
    )

    t_tiles = time.perf_counter()
    particles_df = build_particle_tile_membership(
        particles_df=particles_df,
        tile_records=ctx["tile_records"],
        min_x=ctx["min_x"],
        min_y=ctx["min_y"],
        tile_h=ctx["tile_h"],
        tile_w=ctx["tile_w"],
        logger=logger
    )
    timed_message(logger, f"[timing] build_particle_tile_membership wrapper total: {format_seconds(time.perf_counter() - t_tiles)}")

    t_nn = time.perf_counter()
    particles_df = add_nearest_neighbor_metrics(
        particles_df=particles_df,
        pixel_size_um=cfg.pixel_size_um,
        exclude_border_for_mnn=cfg.exclude_border_touching_for_mnn,
        exclude_border_for_cluster=cfg.exclude_border_touching_for_cluster,
        cluster_threshold_um=cfg.cluster_threshold_um,
        logger=logger
    )
    timed_message(logger, f"[timing] add_nearest_neighbor_metrics wrapper total: {format_seconds(time.perf_counter() - t_nn)}")

    summary_row = {
        "mosaic_width_px": ctx["out_w"],
        "mosaic_height_px": ctx["out_h"],
        "sample_pixels": sample_pixels,
        "confident_pixels": confident_pixels,
        "uncertain_pixels": uncertain_pixels,
        "fraction_confident_in_sample": confident_pixels / sample_pixels if sample_pixels > 0 else np.nan,
        "fraction_uncertain_in_sample": uncertain_pixels / sample_pixels if sample_pixels > 0 else np.nan,
        "pixel_size_um": cfg.pixel_size_um,
        "density_heatmap_bin_size_um": cfg.density_heatmap_bin_size_um,
        "cluster_threshold_um": cfg.cluster_threshold_um,
        "uncertain_margin_threshold": cfg.uncertain_margin_threshold,
        "exclude_border_touching_for_shape_metrics": cfg.exclude_border_touching_for_shape_metrics,
        "exclude_border_touching_for_mnn": cfg.exclude_border_touching_for_mnn,
        "exclude_border_touching_for_cluster": cfg.exclude_border_touching_for_cluster,

        "ti_tial3_ring_handling_enabled": ring_settings["enabled"],
        "ti_phase_for_ring_handling": ring_settings["ti_phase"],
        "tial3_phase_for_ring_handling": ring_settings["tial3_phase"],
        "ti_min_probability": ring_settings["ti_min_probability"],
        "tial3_min_probability": ring_settings["tial3_min_probability"],
        "ti_tial3_probability_difference_uncertain": ring_settings["probability_difference_uncertain"],
        "ti_tial3_candidate_sum_probability": ring_settings["candidate_sum_probability"],
    }

    if ring_settings["enabled"] and ti_tial3_uncertain is not None:
        summary_row["ti_tial3_uncertain_pixels"] = int(np.sum(sample_mask & (ti_tial3_uncertain > 0)))
        summary_row["fraction_ti_tial3_uncertain_in_sample"] = (
            summary_row["ti_tial3_uncertain_pixels"] / sample_pixels if sample_pixels > 0 else np.nan
        )
    else:
        summary_row["ti_tial3_uncertain_pixels"] = 0
        summary_row["fraction_ti_tial3_uncertain_in_sample"] = 0.0

    for phase in effective_phases:
        phase_df = particles_df[particles_df["class_name"] == phase].copy()
        count = phase_results[phase]["count"]
        total_area_px = phase_results[phase]["total_area_px"]

        summary_row[f"{phase}_particle_count"] = count
        summary_row[f"{phase}_area_fraction"] = total_area_px / sample_pixels if sample_pixels > 0 else np.nan
        summary_row[f"{phase}_number_density_per_um2"] = (
            count / (sample_pixels * (cfg.pixel_size_um ** 2)) if sample_pixels > 0 else np.nan
        )
        summary_row[f"{phase}_cluster_fraction_same_threshold"] = (
            float(phase_df["cluster_within_threshold_same"].mean()) if len(phase_df) > 0 else np.nan
        )
        summary_row[f"min_{phase}_particle_area_px"] = cfg.min_particle_area_px_by_phase[phase]
        summary_row[f"label_{phase}_below_area_um2"] = cfg.label_below_area_um2_by_phase[phase]
        summary_row[f"label_all_{phase}_particles"] = cfg.label_all_particles_by_phase[phase]

    summary_df = pd.DataFrame([summary_row])

    ctx["sample_pixels"] = sample_pixels
    ctx["confident_pixels"] = confident_pixels
    ctx["uncertain_pixels"] = uncertain_pixels
    ctx["phase_results"] = phase_results
    ctx["particles_df"] = particles_df
    ctx["summary_df"] = summary_df

    timed_message(logger, f"[timing] analyze_particles_and_statistics total: {format_seconds(time.perf_counter() - t0)}")
    return ctx

def save_extraction_outputs(ctx, logger):
    t0 = time.perf_counter()

    cfg = ctx["cfg"]
    output_folder = ctx["output_folder"]
    segmented_images = ctx["segmented_images"]
    particles_df = ctx["particles_df"]

    particles_df.to_csv(output_folder / "particle_statistics.csv", index=False)
    ctx["summary_df"].to_csv(output_folder / "summary.csv", index=False)

    #save_boundaries_json(ctx["all_sample_boundaries"], output_folder / "all_sample_boundaries.json")
    #save_boundaries_json(ctx["included_sample_boundaries"], output_folder / "included_sample_boundaries.json")

    if cfg.save_stitched_outputs and (
        cfg.make_stitched_labels_tif or
        cfg.make_stitched_labels_png or
        cfg.make_stitched_confidence_tif or
        cfg.make_stitched_confidence_png
    ):
        stitched_labels = np.array(ctx["labels_mm"])
        stitched_label_rgb = colorize_labels(stitched_labels, cfg)
        stitched_conf = np.array(ctx["conf_margin_mm"], dtype=np.float32)

        if cfg.make_stitched_labels_tif:
            tiff.imwrite(output_folder / "stitched_labels.tif", stitched_labels.astype(np.uint8))

        if cfg.make_stitched_labels_png:
            Image.fromarray(stitched_label_rgb).save(output_folder / "stitched_labels_color.png")

        if cfg.make_stitched_confidence_tif:
            tiff.imwrite(output_folder / "stitched_confidence_margin.tif", stitched_conf)

        if cfg.make_stitched_confidence_png:
            save_confidence_heatmap(stitched_conf, output_folder / "stitched_confidence_margin.png")

    if cfg.save_stitched_outputs:
        for phase in ctx["effective_phases"]:
            if cfg.make_stitched_phase_mask_tif:
                tiff.imwrite(
                    output_folder / f"stitched_{phase}_mask.tif",
                    ctx["phase_results"][phase]["filtered_mask"].astype(np.uint8)
                )
            if cfg.make_stitched_phase_labeled_tif:
                tiff.imwrite(
                    output_folder / f"stitched_{phase}_labeled.tif",
                    ctx["phase_results"][phase]["labeled_img"].astype(np.int32)
                )

    if cfg.save_per_tile_outputs:
        if cfg.make_per_tile_outputs:
            save_per_tile_requested_outputs(
                tile_records=ctx["tile_records"],
                labels_mm=ctx["labels_mm"],
                conf_margin_mm=ctx["conf_margin_mm"],
                global_particle_df=particles_df,
                min_x=ctx["min_x"],
                min_y=ctx["min_y"],
                output_folder=output_folder,
                raw_files=ctx["raw_files"],
                phases_of_interest=ctx["effective_phases"],
                cfg=cfg
            )

        if cfg.make_masked_tile_exports:
            ring_settings = get_ti_tial3_ring_settings(ctx)

            save_requested_masked_tile_images(
                tile_records=ctx["tile_records"],
                labels_mm=ctx["labels_mm"],
                conf_margin_mm=ctx["conf_margin_mm"],
                global_particle_df=particles_df,
                min_x=ctx["min_x"],
                min_y=ctx["min_y"],
                segmented_images=segmented_images,
                raw_files=ctx["raw_files"],
                phases_of_interest=ctx["effective_phases"],
                cfg=cfg,
                ti_tial3_uncertain_mm=ctx.get("ti_tial3_uncertain_mm", None),
                ti_tial3_uncertain_color=ring_settings["display_color"]
            )

    timed_message(logger, f"[timing] save_extraction_outputs total: {format_seconds(time.perf_counter() - t0)}")
    return ctx


def main():
    raw_cfg = load_yaml_config(CONFIG_PATH)
    cfg, defaults_used = build_config_from_yaml(raw_cfg)

    output_folder = cfg.scene_root / OUTPUT_FOLDER_NAME
    ensure_dir(output_folder)

    logger = setup_logger("segmentation_extract_particles", output_folder / EXTRACT_LOG_FILENAME)

    print_defaults_report(defaults_used, logger=logger)
    logger.info(f"Scene root: {cfg.scene_root}")
    logger.info(f"Working dir: {cfg.working_dir}")
    logger.info(f"Using probability folder: {cfg.scene_root / TEST_PROB_FOLDER_NAME}")
    logger.info(f"Using output folder: {output_folder}")

    overall_t0 = time.perf_counter()

    ctx = setup_and_load_inputs(cfg, defaults_used, logger, raw_cfg)
    ctx["raw_yaml"] = raw_cfg

    #"""
    #below is for full run. comment out to only make segmented images
    compute_labels_and_confidence_streamed(ctx, logger)
    analyze_particles_and_statistics(ctx, logger)
    save_extraction_outputs(ctx, logger)
    """
    #block below is to just make the segmented images w/out redoing analysis
    compute_labels_and_confidence_streamed(ctx, logger)

    ring_settings = get_ti_tial3_ring_settings(ctx)

    save_requested_masked_tile_images(
        tile_records=ctx["tile_records"],
        labels_mm=ctx["labels_mm"],
        conf_margin_mm=ctx["conf_margin_mm"],
        global_particle_df=pd.DataFrame(),
        min_x=ctx["min_x"],
        min_y=ctx["min_y"],
        segmented_images=ctx["segmented_images"],
        raw_files=ctx["raw_files"],
        phases_of_interest=ctx["effective_phases"],
        cfg=ctx["cfg"],
        ti_tial3_uncertain_mm=ctx.get("ti_tial3_uncertain_mm", None),
        ti_tial3_uncertain_color=ring_settings["display_color"]
    )
    #end of block for just making segmented images
    """
    elapsed = time.perf_counter() - overall_t0
    msg = f"Extraction complete in {format_seconds(elapsed)}"
    print(msg)
    logger.info(msg)


if __name__ == "__main__":
    main()