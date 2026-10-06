import os
import sys
import csv
import re
import numpy as np
import cv2
from PIL import Image


# -----------------------------------------------------------------------------------------------------------------------------------------
### USER INPUTS

csv_path = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Four Part Middle Stitching\combined_4part_tile_positions.csv"

output_path = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Four Part Middle Stitching\combined_4part_full_stitch.png"

segmented_or_raw = "raw"  # "raw" or "segmented"

# If True, save as 8-bit PNG/TIF.
# For raw mosaics this is usually True if saving PNG.
# For segmented label images, usually False.
export_8bit = True

# 8-bit conversion mode:
#   "clip"      = clip values to 0-255
#   "normalize" = scale stitched image min/max to 0-255
#   "binary"    = values > 0 become 255
eightbit_mode = "normalize"

# Blend overlapping tiles by averaging.
# For raw images: True is usually good.
# For segmented labels/masks: False is usually better.
blend = True

# Split the output vertically into sections to reduce memory use.
# Use 1 for a single full output.
num_sections = 1

# CSV delimiter:
#   "auto", ",", "\t", or ";"
csv_delimiter = "auto"

# If your CSV tile_path points to raw files but you want to stitch segmented files,
# set this to True and configure segmented_folder/segmented_filename_format below.
use_segmented_path_override = False

segmented_folder = r"E:\AA7075 RAM2 Polished\SquareDuct_AB\Top_Top\Scene_1\Segmented Images Column Corrected\per_tile_segmented_masked"
segmented_filename_format = "tile_{idx:04d}_segmented_masked.png"

# -----------------------------------------------------------------------------------------------------------------------------------------
# Mode-specific interpolation

if segmented_or_raw == "segmented":
    warp_interpolation = cv2.INTER_NEAREST
    export_8bit = False
    blend = False
    use_segmented_path_override = True

elif segmented_or_raw == "raw":
    warp_interpolation = cv2.INTER_LINEAR

else:
    print("Please enter segmented_or_raw as 'raw' or 'segmented'.")
    sys.exit()


# -----------------------------------------------------------------------------------------------------------------------------------------
# Helper functions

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


def parse_tile_index(raw_name):
    raw_name = str(raw_name).strip()

    try:
        return int(float(raw_name))
    except ValueError:
        pass

    base = os.path.basename(raw_name)
    stem = os.path.splitext(base)[0]

    match = re.search(r"tile[_-]?(\d+)", stem, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))

    match = re.search(r"(\d+)", stem)
    if match:
        return int(match.group(1))

    raise ValueError(f"Could not parse tile index from: {raw_name}")


def convert_to_8bit(mosaic, mode="clip"):
    if mode == "clip":
        return np.clip(mosaic, 0, 255).astype(np.uint8)

    elif mode == "normalize":
        finite = np.isfinite(mosaic)

        if not np.any(finite):
            return np.zeros_like(mosaic, dtype=np.uint8)

        min_val = np.min(mosaic[finite])
        max_val = np.max(mosaic[finite])

        if max_val == min_val:
            return np.zeros_like(mosaic, dtype=np.uint8)

        mosaic_8bit = (mosaic - min_val) / (max_val - min_val) * 255
        return np.clip(mosaic_8bit, 0, 255).astype(np.uint8)

    elif mode == "binary":
        return (mosaic > 0).astype(np.uint8) * 255

    else:
        raise ValueError(f"Unknown eightbit_mode: {mode}")


def read_image(path):
    """
    Read image using cv2 while preserving bit depth.

    Returns:
        numpy array
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if img is None:
        raise RuntimeError(f"Could not read image: {path}")

    return img


def get_segmented_path_from_record(rec):
    """
    Convert raw tile path from CSV to corresponding segmented tile path.

    Example:
        ...\Scene_1\Column Downselect raw tiles\tile_0090.tif

    becomes:
        ...\Scene_1\Segmented Images Column Downselect\per_tile_segmented_masked\tile_0090_segmented_masked.png
    """
    raw_tile_path = rec.get("tile_path", "").strip()

    raw_tile_dir = os.path.dirname(raw_tile_path)
    scene_dir = os.path.dirname(raw_tile_dir)

    tile_filename = os.path.basename(raw_tile_path)
    tile_index = parse_tile_index(tile_filename)

    segmented_dir = os.path.join(
        scene_dir,
        "Segmented Images Column Downselect",
        "per_tile_segmented_masked"
    )

    segmented_filename = f"tile_{tile_index:04d}_segmented_masked.png"

    return os.path.join(segmented_dir, segmented_filename)

def load_affine_tile_records(csv_path, csv_delimiter="auto"):
    """
    Load tile records from the enhanced affine CSV.

    Required columns:
        tile_path
        tile_to_canvas_m00
        tile_to_canvas_m01
        tile_to_canvas_m02
        tile_to_canvas_m10
        tile_to_canvas_m11
        tile_to_canvas_m12

    Strongly recommended columns:
        out_width_px
        out_height_px
    """
    delimiter = detect_csv_delimiter(csv_path, csv_delimiter=csv_delimiter)

    records = []

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        fieldnames = reader.fieldnames or []

        required = {
            "tile_path",
            "tile_to_canvas_m00",
            "tile_to_canvas_m01",
            "tile_to_canvas_m02",
            "tile_to_canvas_m10",
            "tile_to_canvas_m11",
            "tile_to_canvas_m12"
        }

        missing = required - set(fieldnames)

        if missing:
            raise ValueError(
                f"CSV is missing required affine columns: {missing}\n"
                f"Available columns are: {fieldnames}"
            )

        for row_number, row in enumerate(reader, start=2):
            tile_path = row["tile_path"].strip()

            if use_segmented_path_override:
                tile_path = get_segmented_path_from_record(row)

            M = np.array([
                [
                    float(row["tile_to_canvas_m00"]),
                    float(row["tile_to_canvas_m01"]),
                    float(row["tile_to_canvas_m02"])
                ],
                [
                    float(row["tile_to_canvas_m10"]),
                    float(row["tile_to_canvas_m11"]),
                    float(row["tile_to_canvas_m12"])
                ]
            ], dtype=np.float32)

            tile_filename = row.get("tile_filename", os.path.basename(tile_path)).strip()
            source_mosaic = row.get("source_mosaic", "").strip()

            tile_index = parse_tile_index(tile_filename)

            out_width_px = row.get("out_width_px", "").strip()
            out_height_px = row.get("out_height_px", "").strip()

            if out_width_px != "":
                out_width_px = int(round(float(out_width_px)))
            else:
                out_width_px = None

            if out_height_px != "":
                out_height_px = int(round(float(out_height_px)))
            else:
                out_height_px = None

            records.append({
                "row_number": row_number,
                "tile_index": tile_index,
                "tile_filename": tile_filename,
                "source_mosaic": source_mosaic,
                "tile_path": tile_path,
                "M_tile_to_canvas": M,
                "out_width_px": out_width_px,
                "out_height_px": out_height_px
            })

    if not records:
        raise ValueError("No tile records found in CSV.")

    print(f"Loaded {len(records)} affine tile records.")
    print(f"CSV delimiter used: {delimiter!r}")

    return records


def compute_output_size_from_records(records):
    """
    Prefer out_width_px/out_height_px from CSV.

    If those are missing, compute output bounds by transforming tile corners.
    """
    widths = [r["out_width_px"] for r in records if r["out_width_px"] is not None]
    heights = [r["out_height_px"] for r in records if r["out_height_px"] is not None]

    if widths and heights:
        out_w = max(widths)
        out_h = max(heights)
        return out_w, out_h

    print("CSV does not contain out_width_px/out_height_px. Computing bounds from tile corners...")

    all_points = []

    for rec in records:
        path = rec["tile_path"]

        if not os.path.exists(path):
            continue

        img = read_image(path)
        h, w = img.shape[:2]

        corners = np.array([
            [0, 0, 1],
            [w, 0, 1],
            [w, h, 1],
            [0, h, 1]
        ], dtype=np.float32).T

        M = rec["M_tile_to_canvas"]
        transformed = M @ corners

        all_points.append(transformed.T)

    if not all_points:
        raise RuntimeError("Could not compute output size because no tile images were readable.")

    all_points = np.vstack(all_points)

    min_x = float(np.floor(all_points[:, 0].min()))
    min_y = float(np.floor(all_points[:, 1].min()))
    max_x = float(np.ceil(all_points[:, 0].max()))
    max_y = float(np.ceil(all_points[:, 1].max()))

    if abs(min_x) > 1e-6 or abs(min_y) > 1e-6:
        print("Warning: computed affine coordinates do not start at 0,0.")
        print(f"Computed min_x={min_x}, min_y={min_y}")
        print("This script expects tile_to_canvas matrices already shifted into final canvas coordinates.")

    out_w = int(np.ceil(max_x))
    out_h = int(np.ceil(max_y))

    return out_w, out_h


def filter_existing_tiles(records):
    existing = []
    missing = []

    for rec in records:
        path = rec["tile_path"]

        if os.path.exists(path):
            existing.append(rec)
        else:
            missing.append((rec["row_number"], rec["tile_index"], rec["source_mosaic"], path))

    if missing:
        print(f"Warning: {len(missing)} tile files were not found.")
        print("First missing entries:")
        for item in missing[:20]:
            print("  ", item)

    if not existing:
        raise RuntimeError("No tile images found.")

    return existing


def section_label(section_index, num_sections):
    if num_sections == 1:
        return ""

    if num_sections == 2:
        return ["top", "bottom"][section_index]

    if num_sections == 3:
        return ["top", "middle", "bottom"][section_index]

    return f"section_{section_index + 1:02d}"


def section_output_path(output_path, section_index, num_sections):
    if num_sections == 1:
        return output_path

    root, ext = os.path.splitext(output_path)
    label = section_label(section_index, num_sections)

    return f"{root}_{label}{ext}"


def save_affine_section(
    records,
    out_w,
    out_h,
    section_y0,
    section_y1,
    output_path,
    blend=True,
    export_8bit=False,
    eightbit_mode="normalize",
    warp_interpolation=cv2.INTER_LINEAR
):
    """
    Affine-warp all tiles into one vertical section.

    The CSV matrix maps:

        local tile coordinates -> full final canvas coordinates

    For sectioned output, we subtract section_y0 from the y-translation.
    """
    section_h = section_y1 - section_y0

    # Determine image shape/dtype from first readable image.
    first_img = read_image(records[0]["tile_path"])
    dtype = first_img.dtype
    is_color = first_img.ndim == 3

    if is_color:
        channels = first_img.shape[2]
        accum = np.zeros((section_h, out_w, channels), dtype=np.float32)
    else:
        accum = np.zeros((section_h, out_w), dtype=np.float32)

    weight = np.zeros((section_h, out_w), dtype=np.float32)

    placed_count = 0

    sorted_records = sorted(
        records,
        key=lambda r: (
            r.get("source_mosaic", ""),
            r["tile_index"],
            r.get("row_number", 0)
        )
    )

    for rec in sorted_records:
        img = read_image(rec["tile_path"])
        h, w = img.shape[:2]

        M_full = rec["M_tile_to_canvas"].copy()

        # Quick intersection check using transformed corners.
        corners = np.array([
            [0, 0, 1],
            [w, 0, 1],
            [w, h, 1],
            [0, h, 1]
        ], dtype=np.float32).T

        transformed = M_full @ corners
        y_min = transformed[1, :].min()
        y_max = transformed[1, :].max()

        if y_max < section_y0 or y_min > section_y1:
            continue

        # Convert full-canvas transform to section-local transform.
        M_section = M_full.copy()
        M_section[1, 2] -= section_y0

        warped = cv2.warpAffine(
            img,
            M_section,
            (out_w, section_h),
            flags=warp_interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        mask_src = np.ones((h, w), dtype=np.uint8) * 255

        mask = cv2.warpAffine(
            mask_src,
            M_section,
            (out_w, section_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        mask_f = (mask > 0).astype(np.float32)

        if blend:
            if is_color:
                accum += warped.astype(np.float32) * mask_f[..., None]
            else:
                accum += warped.astype(np.float32) * mask_f

            weight += mask_f

        else:
            valid = mask > 0

            if is_color:
                accum[valid, :] = warped[valid, :].astype(np.float32)
            else:
                accum[valid] = warped[valid].astype(np.float32)

            weight[valid] = 1.0

        placed_count += 1

        if placed_count % 50 == 0:
            print(f"  Placed {placed_count} tiles in this section")

    if blend:
        valid = weight > 0

        if is_color:
            output = np.zeros_like(accum)
            output[valid, :] = accum[valid, :] / weight[valid, None]
        else:
            output = np.zeros_like(accum)
            output[valid] = accum[valid] / weight[valid]
    else:
        output = accum

    if export_8bit:
        output = convert_to_8bit(output, mode=eightbit_mode)

    else:
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            output = np.clip(output, info.min, info.max).astype(dtype)
        else:
            output = output.astype(dtype)

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    ok = cv2.imwrite(str(output_path), output)

    if not ok:
        raise RuntimeError(f"Could not write output image: {output_path}")

    print(f"  Saved: {output_path}")
    print(f"  Section size: {out_w} x {section_h}")
    print(f"  Tiles used in section: {placed_count}")


def stitch_affine_from_csv(
    csv_path,
    output_path,
    num_sections=1,
    blend=True,
    export_8bit=False,
    eightbit_mode="normalize",
    warp_interpolation=cv2.INTER_LINEAR,
    csv_delimiter="auto"
):
    records = load_affine_tile_records(
        csv_path,
        csv_delimiter=csv_delimiter
    )

    records = filter_existing_tiles(records)

    out_w, out_h = compute_output_size_from_records(records)

    print("")
    print("AFFINE STITCHING SUMMARY")
    print("------------------------")
    print(f"Found tiles: {len(records)}")
    print(f"Output size: {out_w} x {out_h}")
    print(f"Blend overlaps: {blend}")
    print(f"Export 8-bit: {export_8bit}")
    print(f"Number of vertical sections: {num_sections}")
    print(f"Output path: {output_path}")

    section_edges = np.linspace(0, out_h, num_sections + 1)
    section_edges = np.round(section_edges).astype(int)

    for section_index in range(num_sections):
        section_y0 = int(section_edges[section_index])
        section_y1 = int(section_edges[section_index + 1])

        section_path = section_output_path(
            output_path,
            section_index,
            num_sections
        )

        print("")
        print(f"Processing section {section_index + 1}/{num_sections}")
        print(f"Full-canvas y range: {section_y0} to {section_y1}")

        save_affine_section(
            records=records,
            out_w=out_w,
            out_h=out_h,
            section_y0=section_y0,
            section_y1=section_y1,
            output_path=section_path,
            blend=blend,
            export_8bit=export_8bit,
            eightbit_mode=eightbit_mode,
            warp_interpolation=warp_interpolation
        )


if __name__ == "__main__":
    stitch_affine_from_csv(
        csv_path=csv_path,
        output_path=output_path,
        num_sections=num_sections,
        blend=blend,
        export_8bit=export_8bit,
        eightbit_mode=eightbit_mode,
        warp_interpolation=warp_interpolation,
        csv_delimiter=csv_delimiter
    )