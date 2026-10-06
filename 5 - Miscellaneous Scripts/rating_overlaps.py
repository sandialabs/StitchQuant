from pathlib import Path
import math
import csv

import numpy as np
import pandas as pd
import cv2
from PIL import Image


# =============================================================================
# USER SETTINGS
# =============================================================================

AFFINE_CSV = Path(
    r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Four Part Middle Stitching\combined_4part_tile_positions.csv"
)

OUTPUT_DIR = Path(
    r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Four Part Middle Stitching\Overlap Alignment Scores"
)

PROB_FOLDER_NAME = "Prob Maps Column Downselect"

# Use full-resolution reference-frame transforms.
TRANSFORM_PREFIX = "tile_to_ref"

SOURCE_ROOTS = {
    "A_lower_middle_transformed_to_B": Path(r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Middle_1\Scene_1"),
    "B_bottom_reference": Path(r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Bottom\Scene_1"),
    "C_upper_middle_transformed_to_B": Path(r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Middle_2\Scene_1"),
    "D_top_transformed_to_B": Path(r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Top\Scene_1"),
}

# Bottom-to-top order. Adjacent pairs are created automatically from this.
SECTION_ORDER = [
    "B_bottom_reference",
    "A_lower_middle_transformed_to_B",
    "C_upper_middle_transformed_to_B",
    "D_top_transformed_to_B",
]

ADJACENT_PAIRS = list(zip(SECTION_ORDER[:-1], SECTION_ORDER[1:]))

CHUNK_ROWS = 128

# Only affects diagnostic PNGs, not numeric scores.
DISAGREEMENT_DOWNSAMPLE = 20

NORMALIZE_INTEGER_PROBS = True


# =============================================================================
# HELPERS
# =============================================================================

def load_probability_map(path: Path) -> np.ndarray:
    """
    Returns probability map as float32 H x W x C.
    Handles common TIFF arrangements: HWC or CHW.
    """
    try:
        import tifffile
        arr = tifffile.imread(path)
    except Exception:
        img = Image.open(path)
        frames = []
        try:
            while True:
                frames.append(np.array(img))
                img.seek(img.tell() + 1)
        except EOFError:
            pass

        if len(frames) > 1:
            arr = np.stack(frames, axis=0)
        else:
            arr = frames[0]

    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim != 3:
        raise ValueError(f"Unsupported probability map shape {arr.shape}: {path}")

    # Convert CHW -> HWC if needed.
    if arr.shape[0] <= 16 and arr.shape[1] > 64 and arr.shape[2] > 64:
        arr = np.transpose(arr, (1, 2, 0))

    arr = arr.astype(np.float32)

    if NORMALIZE_INTEGER_PROBS and arr.max() > 1.5:
        if arr.max() <= 255:
            arr /= 255.0
        elif arr.max() <= 65535:
            arr /= 65535.0

    return arr


def prob_path_for_tile(source_mosaic: str, tile_filename: str) -> Path:
    scene_root = SOURCE_ROOTS[source_mosaic]
    prob_dir = scene_root / PROB_FOLDER_NAME
    stem = Path(tile_filename).stem

    candidates = [
        prob_dir / f"{stem}_prob.tif",
        prob_dir / f"{stem}_prob.tiff",
        prob_dir / f"{stem}.tif",
        prob_dir / f"{stem}.tiff",
    ]

    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(
        f"No probability map found for {source_mosaic}, {tile_filename}. Tried:\n"
        + "\n".join(str(p) for p in candidates)
    )


def get_affine(row):
    p = TRANSFORM_PREFIX
    return np.array(
        [
            [row[f"{p}_m00"], row[f"{p}_m01"], row[f"{p}_m02"]],
            [row[f"{p}_m10"], row[f"{p}_m11"], row[f"{p}_m12"]],
        ],
        dtype=np.float32,
    )


def transformed_bbox(row):
    w = float(row["tile_width_px"])
    h = float(row["tile_height_px"])
    M = get_affine(row)

    corners = np.array(
        [
            [0, 0, 1],
            [w, 0, 1],
            [w, h, 1],
            [0, h, 1],
        ],
        dtype=np.float32,
    )

    xy = corners @ M.T
    xmin = int(math.floor(xy[:, 0].min()))
    xmax = int(math.ceil(xy[:, 0].max()))
    ymin = int(math.floor(xy[:, 1].min()))
    ymax = int(math.ceil(xy[:, 1].max()))

    return xmin, ymin, xmax, ymax


def bbox_intersection(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b

    x0 = max(ax0, bx0)
    y0 = max(ay0, by0)
    x1 = min(ax1, bx1)
    y1 = min(ay1, by1)

    if x0 >= x1 or y0 >= y1:
        return None

    return x0, y0, x1, y1


def bbox_intersects(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0


def union_bbox(rows):
    bboxes = [r["_bbox"] for _, r in rows.iterrows()]
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )


def render_source_chunk(rows, source_name, chunk_bbox, n_classes):
    """
    Warps all intersecting tiles from one source into one chunk bbox.
    Returns:
      probs: H x W x C
      valid: H x W bool
    """
    x0, y0, x1, y1 = chunk_bbox
    out_w = x1 - x0
    out_h = y1 - y0

    prob_sum = np.zeros((out_h, out_w, n_classes), dtype=np.float32)
    weight_sum = np.zeros((out_h, out_w), dtype=np.float32)

    for _, row in rows.iterrows():
        if not bbox_intersects(row["_bbox"], chunk_bbox):
            continue

        prob_path = prob_path_for_tile(source_name, row["tile_filename"])
        prob = load_probability_map(prob_path)

        if prob.shape[2] != n_classes:
            raise ValueError(
                f"Class count mismatch for {prob_path}: "
                f"expected {n_classes}, got {prob.shape[2]}"
            )

        M = get_affine(row).copy()
        M[0, 2] -= x0
        M[1, 2] -= y0

        h, w = prob.shape[:2]
        weight = np.ones((h, w), dtype=np.float32)

        warped_prob = cv2.warpAffine(
            prob,
            M,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        warped_weight = cv2.warpAffine(
            weight,
            M,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        if warped_prob.ndim == 2:
            warped_prob = warped_prob[:, :, None]

        prob_sum += warped_prob * warped_weight[:, :, None]
        weight_sum += warped_weight

    valid = weight_sum > 1e-6

    probs = np.zeros_like(prob_sum, dtype=np.float32)
    probs[valid] = prob_sum[valid] / weight_sum[valid, None]

    return probs, valid


def top2_confidence(probs):
    part = np.partition(probs, -2, axis=2)
    second = part[:, :, -2]
    top = part[:, :, -1]
    return top - second, top


def resize_disagreement_chunk(disagree_float, valid_float, out_w_ds, out_h_ds):
    if out_h_ds <= 0 or out_w_ds <= 0:
        return None

    disagree_ds = cv2.resize(
        disagree_float.astype(np.float32),
        (out_w_ds, out_h_ds),
        interpolation=cv2.INTER_AREA,
    )

    valid_ds = cv2.resize(
        valid_float.astype(np.float32),
        (out_w_ds, out_h_ds),
        interpolation=cv2.INTER_AREA,
    )

    img = np.full((out_h_ds, out_w_ds), 255, dtype=np.uint8)
    good = valid_ds > 0.05
    img[good] = np.clip(disagree_ds[good] * 255, 0, 255).astype(np.uint8)

    return img


# =============================================================================
# MAIN
# =============================================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    missing_sources = [s for s in SECTION_ORDER if s not in SOURCE_ROOTS]
    if missing_sources:
        raise RuntimeError(f"SECTION_ORDER contains sources missing from SOURCE_ROOTS: {missing_sources}")

    print("Adjacent pairs to score:")
    for a, b in ADJACENT_PAIRS:
        print(f"  {a} vs {b}")

    df = pd.read_csv(AFFINE_CSV, sep=None, engine="python")
    df = df[df["source_mosaic"].isin(SOURCE_ROOTS.keys())].copy()

    if df.empty:
        raise RuntimeError("No rows matched SOURCE_ROOTS source_mosaic names.")

    required_cols = [
        "source_mosaic",
        "tile_filename",
        "tile_width_px",
        "tile_height_px",
        f"{TRANSFORM_PREFIX}_m00",
        f"{TRANSFORM_PREFIX}_m01",
        f"{TRANSFORM_PREFIX}_m02",
        f"{TRANSFORM_PREFIX}_m10",
        f"{TRANSFORM_PREFIX}_m11",
        f"{TRANSFORM_PREFIX}_m12",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing required CSV columns: {missing}")

    df["_bbox"] = df.apply(transformed_bbox, axis=1)

    first = df.iloc[0]
    first_prob = load_probability_map(
        prob_path_for_tile(first["source_mosaic"], first["tile_filename"])
    )
    n_classes = first_prob.shape[2]
    print(f"Detected {n_classes} classes.")

    results = []

    for source_a, source_b in ADJACENT_PAIRS:
        print(f"\nScoring overlap: {source_a} vs {source_b}")

        rows_a = df[df["source_mosaic"] == source_a].copy()
        rows_b = df[df["source_mosaic"] == source_b].copy()

        if rows_a.empty or rows_b.empty:
            print("  Skipping: missing rows.")
            continue

        bbox_a = union_bbox(rows_a)
        bbox_b = union_bbox(rows_b)
        overlap_bbox = bbox_intersection(bbox_a, bbox_b)

        if overlap_bbox is None:
            print("  No geometric overlap.")
            continue

        ox0, oy0, ox1, oy1 = overlap_bbox
        overlap_w = ox1 - ox0
        overlap_h = oy1 - oy0

        print(f"  Overlap bbox: {overlap_bbox}")
        print(f"  Size: {overlap_w} x {overlap_h} px")

        total_valid_px = 0
        label_agree_px = 0

        sum_abs_prob_diff = 0.0
        sum_top_prob_diff = 0.0
        sum_conf_a = 0.0
        sum_conf_b = 0.0
        sum_weighted_agree = 0.0
        sum_conf_weight = 0.0

        ds = DISAGREEMENT_DOWNSAMPLE
        map_w = math.ceil(overlap_w / ds)
        map_h = math.ceil(overlap_h / ds)
        disagreement_map = np.full((map_h, map_w), 255, dtype=np.uint8)

        for y_start in range(oy0, oy1, CHUNK_ROWS):
            y_end = min(y_start + CHUNK_ROWS, oy1)
            chunk_bbox = (ox0, y_start, ox1, y_end)

            probs_a, valid_a = render_source_chunk(rows_a, source_a, chunk_bbox, n_classes)
            probs_b, valid_b = render_source_chunk(rows_b, source_b, chunk_bbox, n_classes)

            valid = valid_a & valid_b
            n_valid = int(valid.sum())

            if n_valid == 0:
                continue

            labels_a = np.argmax(probs_a, axis=2)
            labels_b = np.argmax(probs_b, axis=2)
            agree = labels_a == labels_b

            conf_a, top_a = top2_confidence(probs_a)
            conf_b, top_b = top2_confidence(probs_b)

            abs_prob_diff = np.abs(probs_a - probs_b).mean(axis=2)
            top_prob_diff = np.abs(top_a - top_b)
            conf_weight = 0.5 * (conf_a + conf_b)

            total_valid_px += n_valid
            label_agree_px += int((agree & valid).sum())

            sum_abs_prob_diff += float(abs_prob_diff[valid].sum())
            sum_top_prob_diff += float(top_prob_diff[valid].sum())
            sum_conf_a += float(conf_a[valid].sum())
            sum_conf_b += float(conf_b[valid].sum())

            sum_weighted_agree += float(
                (agree[valid].astype(np.float32) * conf_weight[valid]).sum()
            )
            sum_conf_weight += float(conf_weight[valid].sum())

            local_y0 = y_start - oy0
            local_y1 = y_end - oy0
            map_y0 = local_y0 // ds
            map_y1 = math.ceil(local_y1 / ds)

            chunk_map = resize_disagreement_chunk(
                (~agree).astype(np.float32),
                valid.astype(np.float32),
                map_w,
                map_y1 - map_y0,
            )

            if chunk_map is not None:
                disagreement_map[map_y0:map_y1, :] = chunk_map

            print(f"  rows {y_start} to {y_end} | valid px so far: {total_valid_px}")

        if total_valid_px == 0:
            print("  No valid overlapping pixels.")
            continue

        label_agreement = label_agree_px / total_valid_px
        confidence_weighted_agreement = (
            sum_weighted_agree / sum_conf_weight if sum_conf_weight > 0 else np.nan
        )

        row = {
            "source_a": source_a,
            "source_b": source_b,
            "overlap_bbox_x0": ox0,
            "overlap_bbox_y0": oy0,
            "overlap_bbox_x1": ox1,
            "overlap_bbox_y1": oy1,
            "overlap_bbox_width_px": overlap_w,
            "overlap_bbox_height_px": overlap_h,
            "valid_overlap_pixels": total_valid_px,
            "label_agreement_fraction": label_agreement,
            "label_disagreement_fraction": 1.0 - label_agreement,
            "confidence_weighted_label_agreement": confidence_weighted_agreement,
            "mean_abs_probability_difference": sum_abs_prob_diff / total_valid_px,
            "mean_top_probability_difference": sum_top_prob_diff / total_valid_px,
            "mean_confidence_a": sum_conf_a / total_valid_px,
            "mean_confidence_b": sum_conf_b / total_valid_px,
        }

        results.append(row)

        safe_pair_name = f"{source_a}_VS_{source_b}".replace("/", "_").replace("\\", "_")
        png_path = OUTPUT_DIR / f"overlap_disagreement_{safe_pair_name}.png"
        Image.fromarray(disagreement_map).save(png_path)

        print(f"  Saved: {png_path}")
        print(f"  Label agreement: {label_agreement:.4f}")
        print(f"  Mean abs probability difference: {row['mean_abs_probability_difference']:.4f}")

    if not results:
        raise RuntimeError("No overlap scores were generated.")

    output_csv = OUTPUT_DIR / "overlap_alignment_section_pair_scores.csv"
    pd.DataFrame(results).to_csv(output_csv, index=False)

    print("\nSaved score CSV:")
    print(output_csv)


if __name__ == "__main__":
    main()