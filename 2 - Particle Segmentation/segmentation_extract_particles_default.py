import time
from pathlib import Path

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

CONFIG_PATH = SCRIPT_DIR / "segmentation_analysis_yaml_default.yaml"
TEST_PROB_FOLDER_NAME = "Prob Maps Comparisons"
EXTRACT_LOG_FILENAME = "extract_particles.log"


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

def apply_mask_selection_from_yaml(ctx, logger=None):
    raw_yaml = ctx.get("raw_yaml", {})
    masked_indices = set(raw_yaml.get("masked_tile_indices", []))

    for tile in ctx["tile_records"]:
        tile["use_mask"] = tile["index"] in masked_indices

    if logger is not None:
        logger.info(f"Using masks only for tile indices: {sorted(masked_indices)}")


def get_tile_mask(tile, tile_h, tile_w):
    if tile.get("use_mask", False):
        return load_mask(tile["mask_path"])

    return np.ones((tile_h, tile_w), dtype=bool)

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
        mask = get_tile_mask(tile, h, w)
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

def setup_and_load_inputs(cfg, defaults_used, logger):
    t0 = time.perf_counter()

    prob_folder = cfg.scene_root / TEST_PROB_FOLDER_NAME
    mask_folder = cfg.scene_root / "Masked Tiles"
    raw_folder = cfg.scene_root / "tiles_nonblank"
    boundary_folder = cfg.scene_root / "Boundaries"
    output_folder = cfg.scene_root / OUTPUT_FOLDER_NAME
    segmented_images = cfg.scene_root / SEGMENTED_FOLDER_NAME
    stitching_folder = cfg.scene_root / "stitching"

    ensure_dir(output_folder)
    ensure_dir(segmented_images)
    ensure_dir(cfg.working_dir)

    save_user_settings_txt(cfg, defaults_used, output_folder / "user_settings_used.txt")
    save_defaults_report(defaults_used, output_folder / "defaults_used.txt")

    required_dirs = [prob_folder, mask_folder, raw_folder, boundary_folder, stitching_folder]
    for d in required_dirs:
        if not d.exists():
            raise FileNotFoundError(f"Required folder not found: {d}")

    effective_phases = get_effective_phases_of_interest(cfg)
    phase_color_map = get_phase_color_map(cfg, effective_phases)
    class_to_index = {name: i for i, name in enumerate(cfg.class_names)}

    csv_path = find_single_positions_csv(stitching_folder)
    positions = load_positions(csv_path)

    test_prob_files = find_tile_files_by_index(prob_folder, "tile_*_prob.tif")
    if not test_prob_files:
        raise RuntimeError(f"No test probability maps found in {prob_folder}")

    mask_png_files = find_tile_files_by_index(mask_folder, "tile_*_mask.png")
    mask_tif_files = find_tile_files_by_index(mask_folder, "tile_*_mask.tif")
    mask_tiff_files = find_tile_files_by_index(mask_folder, "tile_*_mask.tiff")

    raw_tif_files = find_tile_files_by_index(raw_folder, "tile_*.tif")
    raw_tiff_files = find_tile_files_by_index(raw_folder, "tile_*.tiff")
    raw_png_files = find_tile_files_by_index(raw_folder, "tile_*.png")
    boundary_csv_files = find_tile_files_by_index(boundary_folder, "tile_*.csv")

    raw_files = {}
    raw_files.update(raw_tif_files)
    raw_files.update(raw_tiff_files)
    raw_files.update(raw_png_files)

    mask_files = {}
    mask_files.update(mask_png_files)
    mask_files.update(mask_tif_files)
    mask_files.update(mask_tiff_files)

    selected_test_indices = sorted(test_prob_files.keys())
    timed_message(logger, f"[setup] Found {len(selected_test_indices)} test probability maps")

    for idx in selected_test_indices:
        if idx not in positions:
            raise RuntimeError(f"Selected test tile index {idx} not found in stitching positions CSV")
        if idx not in mask_files:
            raise RuntimeError(f"Selected test tile index {idx} missing mask file")
        if idx not in raw_files:
            raise RuntimeError(f"Selected test tile index {idx} missing raw image")
        if idx not in boundary_csv_files:
            raise RuntimeError(f"Selected test tile index {idx} missing boundary CSV")

    all_tiles_for_boundary = []
    for idx in selected_test_indices:
        x, y = positions[idx]
        all_tiles_for_boundary.append({
            "index": idx,
            "x": x,
            "y": y,
        })

    tile_records = []
    for idx in selected_test_indices:
        if idx in cfg.omit_tile_indices:
            continue

        x, y = positions[idx]
        prob_path = test_prob_files[idx]
        mask_path = mask_files[idx]

        tile_records.append({
            "index": idx,
            "prob_path": prob_path,
            "mask_path": mask_path,
            "x": x,
            "y": y,
        })

    if not tile_records:
        raise RuntimeError("No usable test tile records found.")

    min_x, min_y, max_x, max_y, tile_h, tile_w = compute_canvas_from_tiles(tile_records, cfg)

    all_sample_boundaries = build_outer_stitched_boundary(
        boundary_files=boundary_csv_files,
        tiles_for_boundary=all_tiles_for_boundary,
        min_x=min_x,
        min_y=min_y
    )

    included_sample_boundaries = build_outer_stitched_boundary(
        boundary_files=boundary_csv_files,
        tiles_for_boundary=tile_records,
        min_x=min_x,
        min_y=min_y
    )

    out_w = max_x - min_x
    out_h = max_y - min_y

    timed_message(
        logger,
        f"[setup] canvas: out_w={out_w}, out_h={out_h}, tile_h={tile_h}, tile_w={tile_w}, selected_tiles={len(tile_records)}"
    )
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

def compute_labels_and_confidence_streamed(ctx, logger):
    t0 = time.perf_counter()

    cfg = ctx["cfg"]
    out_h = ctx["out_h"]
    out_w = ctx["out_w"]
    tile_h = ctx["tile_h"]
    tile_w = ctx["tile_w"]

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

    tile_weight = center_weight_map(tile_h, tile_w, floor=cfg.edge_weight_floor)
    ring_settings = get_ti_tial3_ring_settings(ctx)

    for chunk_i, y0 in enumerate(range(0, out_h, cfg.chunk_rows), start=1):
        t_chunk = time.perf_counter()
        y1 = min(y0 + cfg.chunk_rows, out_h)
        chunk_h = y1 - y0

        prob_sum = np.zeros((len(cfg.class_names), chunk_h, out_w), dtype=np.float32)
        weight_sum = np.zeros((chunk_h, out_w), dtype=np.float32)
        sample_mask_chunk = np.zeros((chunk_h, out_w), dtype=bool)

        for tile in ctx["tile_records"]:
            tx0 = int(round(tile["x"])) - ctx["min_x"]
            ty0 = int(round(tile["y"])) - ctx["min_y"]
            tx1 = tx0 + tile_w
            ty1 = ty0 + tile_h

            if ty1 <= y0 or ty0 >= y1:
                continue

            overlap_y0 = max(y0, ty0)
            overlap_y1 = min(y1, ty1)

            chunk_r0 = overlap_y0 - y0
            chunk_r1 = overlap_y1 - y0
            tile_r0 = overlap_y0 - ty0
            tile_r1 = overlap_y1 - ty0

            prob_stack = load_probability_stack(tile["prob_path"], len(cfg.class_names))
            mask = get_tile_mask(tile, tile_h, tile_w)

            weight_view = tile_weight[tile_r0:tile_r1, :]

            for c in range(len(cfg.class_names)):
                prob_sum[c, chunk_r0:chunk_r1, tx0:tx1] += (
                    prob_stack[c, tile_r0:tile_r1, :] * weight_view
                )

            weight_sum[chunk_r0:chunk_r1, tx0:tx1] += weight_view
            sample_mask_chunk[chunk_r0:chunk_r1, tx0:tx1] |= mask[tile_r0:tile_r1, :]

        denom = weight_sum.copy()
        denom[denom == 0] = 1.0
        prob_sum /= denom[None, :, :]

        labels_chunk, top_prob_chunk, conf_margin_chunk = compute_confidence_margin_from_probs(prob_sum)

        ti_tial3_uncertain_chunk = np.zeros_like(labels_chunk, dtype=np.uint8)

        if ring_settings["enabled"]:
            ti_phase = ring_settings["ti_phase"]
            tial3_phase = ring_settings["tial3_phase"]

            if ti_phase in cfg.class_names and tial3_phase in cfg.class_names:
                ti_idx = cfg.class_names.index(ti_phase)
                tial3_idx = cfg.class_names.index(tial3_phase)

                p_ti = prob_sum[ti_idx]
                p_tial3 = prob_sum[tial3_idx]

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
            f"[timing] streamed labels chunk {chunk_i}: rows {y0}:{y1} -> "
            f"{format_seconds(time.perf_counter() - t_chunk)}"
        )

    ctx["labels_mm"] = labels_mm
    ctx["top_prob_mm"] = top_prob_mm
    ctx["conf_margin_mm"] = conf_margin_mm
    ctx["sample_mask_mm"] = sample_mask_mm
    ctx["ti_tial3_uncertain_mm"] = ti_tial3_uncertain_mm

    timed_message(logger, f"[timing] compute_labels_and_confidence_streamed total: {format_seconds(time.perf_counter() - t0)}")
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

    rows = []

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

    # Add whole-class pixel area fractions for classes that are not treated as particles,
    # especially Al Matrix.
    for class_name in cfg.class_names:
        if class_name not in class_to_index:
            continue

        class_index = class_to_index[class_name]
        class_pixels = int(np.sum((labels_img == class_index) & valid_confident_mask))

        summary_row[f"{class_name}_pixels"] = class_pixels
        summary_row[f"{class_name}_area_fraction"] = (
            class_pixels / sample_pixels if sample_pixels > 0 else np.nan
        )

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

    save_boundaries_json(ctx["all_sample_boundaries"], output_folder / "all_sample_boundaries.json")
    save_boundaries_json(ctx["included_sample_boundaries"], output_folder / "included_sample_boundaries.json")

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

    ctx = setup_and_load_inputs(cfg, defaults_used, logger)
    ctx["raw_yaml"] = raw_cfg
    apply_mask_selection_from_yaml(ctx, logger)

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