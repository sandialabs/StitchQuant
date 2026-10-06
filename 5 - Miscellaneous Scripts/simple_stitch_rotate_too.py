import os
import sys
import csv
import numpy as np
from PIL import Image  


# -----------------------------------------------------------------------------------------------------------------------------------------
### USER INPUTS:

image_folder = r"D:\AA7075 RAM2 Polished\SquareDuct_AB\Bottom\Scene_1\tiles_nonblank_corrected"
#image_folder = r"D:\AA7075 RAM2 Polished\SquareDuct_AB\Bottom\Scene_1\Column Downselect tiles"
#image_folder = r"D:\AA7075 RAM2 Polished\SquareDuct_AB\Bottom\Scene_1\Segmented Images Column Corrected\per_tile_segmented_masked"

csv_path = r"D:\AA7075 RAM2 Polished\SquareDuct_AB\Bottom\Scene_1\stitching\Zeiss_Upright_Scene_1_Brightfield_positions.csv"

output_path = r"D:\AA7075 RAM2 Polished\SquareDuct_AB\Bottom\Scene_1\column_raw_stitch.png"
output_path = r"D:\AA7075 RAM2 Polished\SquareDuct_AB\Bottom\Scene_1\full_area_raw_stitch.png"

segmented_or_raw = "raw"  # must be fully lowercase

# -----------------------------------------------------------------------------------------------------------------------------------------
# FINAL MOSAIC ROTATION OPTIONS
#
# This rotates the completed stitched mosaic image, NOT the individual tile coordinates.
#
# Pillow convention:
#   positive angle = counterclockwise
#   negative angle = clockwise
#
# If your mosaic rotates the wrong direction, flip the sign of final_rotation_deg.
rotate_final_mosaic = False
final_rotation_deg = -3.375

downscale_factor = 0.1

# True expands the output canvas so the rotated corners are not cropped.
# False keeps the original canvas size and crops the rotated corners.
rotation_expand = True

# Fill value for new empty corners after rotation.
# For grayscale/raw images, 0 = black.
rotation_fill_value = 0
# -----------------------------------------------------------------------------------------------------------------------------------------


# Tile image filename format.
# Use {idx} for the tile index.
#
# Examples:
#   Raw/corrected images:
#       "tile_{idx:04d}.tif"
#
#   Segmented/masked images:
#       "tile_{idx:04d}_segmented_masked.png"
#
#   No zero-padding:
#       "tile_{idx}.tif"
#
if segmented_or_raw == "segmented":

    image_filename_format = "tile_{idx:04d}_segmented_masked.png"

    # Resize interpolation mode.
    # Use "bilinear" for regular/raw images.
    # Use "nearest" for segmented masks so label values are preserved.
    resize_mode = "nearest"

    # Rotation interpolation mode.
    # Use "nearest" for segmented masks so label values are preserved.
    rotation_mode = "nearest"

    # Number of vertical sections to split into.
    # IMPORTANT:
    #   If rotate_final_mosaic = True, this must be 1.
    num_sections = 1

    # Downscale factor for output stitching.
    # 1.0 = full resolution
    # 0.5 = half width and half height
    # 0.25 = quarter width and quarter height
    downscale_factor = downscale_factor

    # Export stitched image as 8-bit.
    # True = save as uint8
    # False = preserve original image dtype
    export_8bit = False

    # 8-bit conversion mode:
    # "clip"      = clip values to 0-255
    # "normalize" = scale stitched image min/max to 0-255
    # "binary"    = values > 0 become 255
    eightbit_mode = "normalize"

elif segmented_or_raw == "raw":

    image_filename_format = "tile_{idx:04d}.tif"

    # Resize interpolation mode.
    # Use "bilinear" for regular/raw images.
    # Use "nearest" for segmented masks so label values are preserved.
    resize_mode = "bilinear"

    # Rotation interpolation mode.
    # Recommended:
    #   "bicubic" or "bilinear" for raw images
    #   "nearest" for segmented masks
    rotation_mode = "bicubic"

    # Number of vertical sections to split into.
    # IMPORTANT:
    #   If rotate_final_mosaic = True, this must be 1.
    num_sections = 1

    # Downscale factor for output stitching.
    # 1.0 = full resolution
    # 0.5 = half width and half height
    # 0.25 = quarter width and quarter height
    downscale_factor = downscale_factor

    # Export stitched image as 8-bit.
    # True = save as uint8
    # False = preserve original image dtype
    export_8bit = True

    # 8-bit conversion mode:
    # "clip"      = clip values to 0-255
    # "normalize" = scale stitched image min/max to 0-255
    # "binary"    = values > 0 become 255
    eightbit_mode = "normalize"

else:
    print("please enter raw or segmented")
    sys.exit()
# -----------------------------------------------------------------------------------------------------------------------------------------


def convert_to_8bit(mosaic, mode="clip"):
    """
    Convert stitched mosaic to uint8.

    mode:
        "clip"      : clip values to 0-255
        "normalize" : rescale min/max to 0-255
        "binary"    : values > 0 become 255
    """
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


def get_resample_method(resize_mode="bilinear"):
    """
    Choose resize/rotation method.

    Recommended:
        "bilinear" for regular grayscale/RGB images
        "nearest" for segmented masks / label images
        "bicubic" for smoother final mosaic rotation
    """
    resize_mode = resize_mode.lower()

    try:
        resampling = Image.Resampling
    except AttributeError:
        # Older Pillow compatibility
        resampling = Image

    if resize_mode == "nearest":
        return resampling.NEAREST
    elif resize_mode == "bilinear":
        return resampling.BILINEAR
    elif resize_mode == "bicubic":
        return resampling.BICUBIC
    elif resize_mode == "lanczos":
        return resampling.LANCZOS
    else:
        raise ValueError(
            f"Unknown resize_mode: {resize_mode}. "
            'Use "nearest", "bilinear", "bicubic", or "lanczos".'
        )


def rotate_final_image_if_needed(
    img,
    rotate_final_mosaic=False,
    final_rotation_deg=0.0,
    rotation_mode="bicubic",
    rotation_expand=True,
    rotation_fill_value=0
):
    """
    Rotate the completed stitched mosaic image.

    This rotates the final mosaic as one image, not the individual tile coordinates.

    Pillow convention:
        positive angle = counterclockwise
        negative angle = clockwise
    """
    if not rotate_final_mosaic:
        return img

    if final_rotation_deg is None or abs(final_rotation_deg) < 1e-12:
        return img

    resample = get_resample_method(rotation_mode)

    # Build a fill color compatible with grayscale, RGB, or RGBA images.
    num_bands = len(img.getbands())

    if num_bands == 1:
        fillcolor = rotation_fill_value
    else:
        fillcolor = tuple([rotation_fill_value] * num_bands)

    print(f"  Rotating final mosaic by {final_rotation_deg} degrees")
    print(f"  Rotation mode: {rotation_mode}")
    print(f"  Expand rotated canvas: {rotation_expand}")

    return img.rotate(
        final_rotation_deg,
        resample=resample,
        expand=rotation_expand,
        fillcolor=fillcolor
    )


def resize_image_if_needed(img, downscale_factor, resize_mode="bilinear"):
    """
    Resize PIL image by downscale_factor if needed.
    """
    if downscale_factor == 1.0:
        return img

    if downscale_factor <= 0:
        raise ValueError("downscale_factor must be greater than 0.")

    new_w = max(1, int(round(img.width * downscale_factor)))
    new_h = max(1, int(round(img.height * downscale_factor)))

    return img.resize(
        (new_w, new_h),
        resample=get_resample_method(resize_mode)
    )


def load_positions(csv_path):
    """
    Load tile positions from CSV with columns:
    tile_filename, x_nom, y_nom

    Supports tile_filename values like:
    - 42
    - 42.0
    - tile_0042.tif
    - tile_0042.png

    Returns:
        dict[int, tuple[float, float]]
    """
    positions = {}

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        required = {"tile_filename", "x_nom", "y_nom"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

        for row in reader:
            raw_name = row["tile_filename"].strip()

            try:
                idx = int(float(raw_name))
            except ValueError:
                base = os.path.splitext(raw_name)[0]
                if base.startswith("tile_"):
                    idx = int(base.replace("tile_", ""))
                else:
                    raise ValueError(f"Could not parse tile_filename: {raw_name}")

            x = float(row["x_nom"])
            y = float(row["y_nom"])
            positions[idx] = (x, y)

    if not positions:
        raise ValueError("No tile positions found in CSV.")

    return positions


def tile_filename(image_folder, tile_index, image_filename_format):
    """
    Build tile filename from a user-supplied format string.

    Example formats:
        "tile_{idx:04d}.tif"
        "tile_{idx:04d}_segmented_masked.png"
        "tile_{idx}.png"

    The format string can use:
        {idx}
        {index}
        {tile_index}
    """
    try:
        filename = image_filename_format.format(
            idx=tile_index,
            index=tile_index,
            tile_index=tile_index
        )
    except Exception as e:
        raise ValueError(
            f"Could not apply image_filename_format={image_filename_format!r} "
            f"to tile index {tile_index}."
        ) from e

    return os.path.join(image_folder, filename)


def collect_tiles(image_folder, positions, image_filename_format):
    """
    Build a list of tiles that exist on disk.

    Returns:
        list of dicts with keys: index, path, x, y
    """
    tiles = []
    missing = []

    for idx, (x, y) in positions.items():
        path = tile_filename(image_folder, idx, image_filename_format)

        if os.path.exists(path):
            tiles.append({
                "index": idx,
                "path": path,
                "x": x,
                "y": y
            })
        else:
            missing.append(idx)

    if missing:
        print(f"Warning: {len(missing)} tile files were not found.")
        print("Missing indices:", missing[:20], "..." if len(missing) > 20 else "")

    if not tiles:
        raise ValueError("No matching tile images were found.")

    return tiles


def get_tile_size(sample_path, downscale_factor=1.0, resize_mode="bilinear"):
    """
    Get tile shape after optional downscaling.
    """
    with Image.open(sample_path) as img:
        img = resize_image_if_needed(
            img,
            downscale_factor,
            resize_mode=resize_mode
        )
        arr = np.array(img)

    return arr.shape


def compute_canvas(tiles, downscale_factor=1.0, resize_mode="bilinear"):
    """
    Compute full output canvas bounds using rounded, optionally downscaled x_nom, y_nom and tile size.
    """
    sample_shape = get_tile_size(
        tiles[0]["path"],
        downscale_factor=downscale_factor,
        resize_mode=resize_mode
    )

    tile_h, tile_w = sample_shape[:2]

    xs = [int(round(t["x"] * downscale_factor)) for t in tiles]
    ys = [int(round(t["y"] * downscale_factor)) for t in tiles]

    min_x = min(xs)
    min_y = min(ys)
    max_x = max(xs) + tile_w
    max_y = max(ys) + tile_h

    return min_x, min_y, max_x, max_y, sample_shape


def section_label(section_index, num_sections):
    """
    Make nice labels for common splits.
    """
    if num_sections == 1:
        return ""

    if num_sections == 2:
        labels = ["Top", "bottom"]
        return labels[section_index]

    if num_sections == 3:
        labels = ["Top", "middle", "bottom"]
        return labels[section_index]

    return f"section_{section_index + 1:02d}"


def section_output_path(output_path, section_index, num_sections):
    """
    Build output filename for each section.
    Example:
        segmented_stitch.png -> segmented_stitch_Middle.png
    """
    if num_sections == 1:
        return output_path

    root, ext = os.path.splitext(output_path)
    label = section_label(section_index, num_sections)

    return f"{root}_{label}{ext}"


def save_section_stitch(
    tiles,
    min_x,
    min_y,
    out_w,
    section_y0,
    section_y1,
    sample_shape,
    output_path,
    downscale_factor=1.0,
    export_8bit=False,
    eightbit_mode="clip",
    blend=True,
    resize_mode="bilinear",
    rotate_final_mosaic=False,
    final_rotation_deg=0.0,
    rotation_mode="bicubic",
    rotation_expand=True,
    rotation_fill_value=0
):
    """
    Stitch only one vertical section of the full mosaic.

    section_y0 and section_y1 are in full-canvas pixel coordinates,
    relative to the full stitched image.

    If rotate_final_mosaic=True, this function rotates the completed stitched
    section before saving. For a true full-mosaic rotation, num_sections must be 1.
    """
    section_h = section_y1 - section_y0

    if len(sample_shape) == 2:
        mosaic = np.zeros((section_h, out_w), dtype=np.float32)
        weight = np.zeros((section_h, out_w), dtype=np.float32)
        is_color = False

    elif len(sample_shape) == 3:
        channels = sample_shape[2]
        mosaic = np.zeros((section_h, out_w, channels), dtype=np.float32)
        weight = np.zeros((section_h, out_w, 1), dtype=np.float32)
        is_color = True

    else:
        raise ValueError(f"Unsupported image shape: {sample_shape}")

    placed_count = 0

    for tile in sorted(tiles, key=lambda t: t["index"]):
        with Image.open(tile["path"]) as img:
            img = resize_image_if_needed(
                img,
                downscale_factor,
                resize_mode=resize_mode
            )
            arr = np.array(img).astype(np.float32)

        tile_h, tile_w = arr.shape[:2]

        x0 = int(round(tile["x"] * downscale_factor)) - min_x
        y0 = int(round(tile["y"] * downscale_factor)) - min_y
        x1 = x0 + tile_w
        y1 = y0 + tile_h

        # Check whether this tile intersects the current vertical section
        if y1 <= section_y0 or y0 >= section_y1:
            continue

        # Overlapping region in full-canvas coordinates
        overlap_y0 = max(y0, section_y0)
        overlap_y1 = min(y1, section_y1)

        # Crop rows from the tile
        tile_crop_y0 = overlap_y0 - y0
        tile_crop_y1 = overlap_y1 - y0

        # Destination rows in section mosaic
        dest_y0 = overlap_y0 - section_y0
        dest_y1 = overlap_y1 - section_y0

        # Destination columns are unchanged because we only split vertically
        dest_x0 = x0
        dest_x1 = x1

        arr_crop = arr[tile_crop_y0:tile_crop_y1, :, ...]

        if blend:
            mosaic[dest_y0:dest_y1, dest_x0:dest_x1] += arr_crop

            if is_color:
                weight[dest_y0:dest_y1, dest_x0:dest_x1, 0] += 1
            else:
                weight[dest_y0:dest_y1, dest_x0:dest_x1] += 1

        else:
            mosaic[dest_y0:dest_y1, dest_x0:dest_x1] = arr_crop

            if is_color:
                weight[dest_y0:dest_y1, dest_x0:dest_x1, 0] = 1
            else:
                weight[dest_y0:dest_y1, dest_x0:dest_x1] = 1

        placed_count += 1

        if placed_count % 20 == 0:
            print(f"  Placed {placed_count} tiles in this section")

    if blend:
        weight[weight == 0] = 1
        mosaic = mosaic / weight

    # Convert output dtype
    if export_8bit:
        mosaic = convert_to_8bit(mosaic, mode=eightbit_mode)

    else:
        # Convert back to original dtype range
        with Image.open(tiles[0]["path"]) as img:
            sample_arr = np.array(img)
            sample_dtype = sample_arr.dtype

        if np.issubdtype(sample_dtype, np.integer):
            info = np.iinfo(sample_dtype)
            mosaic = np.clip(mosaic, info.min, info.max).astype(sample_dtype)
        else:
            mosaic = mosaic.astype(sample_dtype)

    out_img = Image.fromarray(mosaic)

    out_img = rotate_final_image_if_needed(
        out_img,
        rotate_final_mosaic=rotate_final_mosaic,
        final_rotation_deg=final_rotation_deg,
        rotation_mode=rotation_mode,
        rotation_expand=rotation_expand,
        rotation_fill_value=rotation_fill_value
    )

    out_img.save(output_path)

    print(f"  Saved section to: {output_path}")
    print(f"  Section size before final rotation: {out_w} x {section_h}")
    print(f"  Output image size after final rotation: {out_img.width} x {out_img.height}")
    print(f"  Tiles used in section: {placed_count}")


def stitch_tiles_split_vertical(
    image_folder,
    csv_path,
    output_path,
    image_filename_format="tile_{idx:04d}.tif",
    num_sections=3,
    downscale_factor=1.0,
    export_8bit=False,
    eightbit_mode="clip",
    blend=True,
    resize_mode="bilinear",
    rotate_final_mosaic=False,
    final_rotation_deg=0.0,
    rotation_mode="bicubic",
    rotation_expand=True,
    rotation_fill_value=0
):
    if num_sections < 1:
        raise ValueError("num_sections must be at least 1.")

    if downscale_factor <= 0:
        raise ValueError("downscale_factor must be greater than 0.")

    if rotate_final_mosaic and num_sections != 1:
        raise ValueError(
            "rotate_final_mosaic=True requires num_sections=1. "
            "Rotating split sections independently is not the same as rotating the full mosaic."
        )

    positions = load_positions(csv_path)

    tiles = collect_tiles(
        image_folder,
        positions,
        image_filename_format=image_filename_format
    )

    min_x, min_y, max_x, max_y, sample_shape = compute_canvas(
        tiles,
        downscale_factor=downscale_factor,
        resize_mode=resize_mode
    )

    out_w = max_x - min_x
    out_h = max_y - min_y

    print(f"Found {len(tiles)} tiles")
    print(f"Image filename format: {image_filename_format}")
    print(f"Resize mode: {resize_mode}")
    print(f"Downscale factor: {downscale_factor}")
    print(f"Full output size after downscaling before final rotation would be: {out_w} x {out_h}")
    print(f"Splitting vertically into {num_sections} section(s)")
    print(f"Rotate final mosaic: {rotate_final_mosaic}")

    if rotate_final_mosaic:
        print(f"Final rotation angle: {final_rotation_deg} degrees")
        print(f"Final rotation mode: {rotation_mode}")
        print(f"Final rotation expand: {rotation_expand}")

    # Split the full height into equal vertical sections
    section_edges = np.linspace(0, out_h, num_sections + 1)
    section_edges = np.round(section_edges).astype(int)

    for section_index in range(num_sections):
        section_y0 = section_edges[section_index]
        section_y1 = section_edges[section_index + 1]

        label = section_label(section_index, num_sections)
        section_path = section_output_path(output_path, section_index, num_sections)

        print("")
        print(f"Processing section {section_index + 1}/{num_sections}: {label}")
        print(f"Full-canvas y range: {section_y0} to {section_y1}")

        save_section_stitch(
            tiles=tiles,
            min_x=min_x,
            min_y=min_y,
            out_w=out_w,
            section_y0=section_y0,
            section_y1=section_y1,
            sample_shape=sample_shape,
            output_path=section_path,
            downscale_factor=downscale_factor,
            export_8bit=export_8bit,
            eightbit_mode=eightbit_mode,
            blend=blend,
            resize_mode=resize_mode,
            rotate_final_mosaic=rotate_final_mosaic,
            final_rotation_deg=final_rotation_deg,
            rotation_mode=rotation_mode,
            rotation_expand=rotation_expand,
            rotation_fill_value=rotation_fill_value
        )


if __name__ == "__main__":
    stitch_tiles_split_vertical(
        image_folder=image_folder,
        csv_path=csv_path,
        output_path=output_path,
        image_filename_format=image_filename_format,
        num_sections=num_sections,
        downscale_factor=downscale_factor,
        export_8bit=export_8bit,
        eightbit_mode=eightbit_mode,
        blend=True,
        resize_mode=resize_mode,
        rotate_final_mosaic=rotate_final_mosaic,
        final_rotation_deg=final_rotation_deg,
        rotation_mode=rotation_mode,
        rotation_expand=rotation_expand,
        rotation_fill_value=rotation_fill_value
    )