from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def read_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    return img


def save_image(path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(path), img)


def image_to_luminance_float(img):
    """
    Convert grayscale or color image to a float32 luminance-like image.
    """
    if img.ndim == 2:
        return img.astype(np.float32)

    if img.ndim == 3:
        # OpenCV reads color as BGR.
        if img.shape[2] >= 3:
            if img.dtype != np.uint8:
                img_norm = normalize_to_uint8(img)
            else:
                img_norm = img

            lab = cv2.cvtColor(img_norm[:, :, :3], cv2.COLOR_BGR2LAB)
            return lab[:, :, 0].astype(np.float32)

    raise ValueError(f"Unsupported image shape: {img.shape}")


def normalize_to_uint8(img, lower_percentile=0.5, upper_percentile=99.5):
    img = img.astype(np.float32)

    low = np.percentile(img, lower_percentile)
    high = np.percentile(img, upper_percentile)

    if high <= low:
        return np.zeros_like(img, dtype=np.uint8)

    out = np.clip(img, low, high)
    out = (out - low) / (high - low)
    out = out * 255.0

    return out.astype(np.uint8)


def save_preview_uint8(path, img):
    preview = normalize_to_uint8(img)
    save_image(path, preview)


def collect_image_paths(input_folder, image_extensions=IMAGE_EXTENSIONS):
    input_folder = Path(input_folder)

    image_paths = [
        p for p in sorted(input_folder.iterdir())
        if p.suffix.lower() in image_extensions
    ]

    if not image_paths:
        raise ValueError(f"No images found in folder: {input_folder}")

    return image_paths


def build_master_illumination_field(
    input_folder,
    blur_sigma=75,
    output_master_npy=None,
    output_master_preview=None,
    max_images=None
):
    """
    Build one master illumination field from a folder of image tiles.

    Each tile contributes a blurred, normalized illumination estimate.
    The final master field is the median of those estimates.

    The resulting master field is normalized to have mean 1.0.
    """

    image_paths = collect_image_paths(input_folder)

    total_images = len(image_paths)

    if max_images is not None:
        max_images = int(max_images)

        if max_images < 1:
            raise ValueError("max_images must be at least 1, or None to use all images.")

        if max_images < total_images:
            # Select evenly spaced images across the full folder instead of only the first N.
            indices = np.linspace(0, total_images - 1, max_images)
            indices = np.round(indices).astype(int)
            image_paths = [image_paths[i] for i in indices]

    print(f"Using {len(image_paths)} image(s) to build master illumination field out of {total_images} available.")

    fields = []
    expected_shape = None

    for i, image_path in enumerate(image_paths, start=1):
        print(f"Estimating illumination from {i}/{len(image_paths)}: {image_path.name}")

        img = read_image(image_path)
        lum = image_to_luminance_float(img)

        if expected_shape is None:
            expected_shape = lum.shape
        elif lum.shape != expected_shape:
            raise ValueError(
                f"Image shape mismatch for {image_path.name}. "
                f"Expected {expected_shape}, got {lum.shape}."
            )

        smooth = cv2.GaussianBlur(
            lum,
            ksize=(0, 0),
            sigmaX=blur_sigma,
            sigmaY=blur_sigma
        )

        median_val = np.median(smooth)

        if median_val <= 0:
            print(f"  Warning: skipping {image_path.name} because median illumination <= 0")
            continue

        # Normalize this tile's illumination field so all tiles contribute equally.
        smooth_normalized = smooth / median_val

        fields.append(smooth_normalized.astype(np.float32))

    if not fields:
        raise ValueError("No valid illumination fields were created.")

    print("Computing median master illumination field...")

    stack = np.stack(fields, axis=0)
    master = np.median(stack, axis=0).astype(np.float32)

    # Normalize master field to mean 1.
    master_mean = np.mean(master)

    if master_mean <= 0:
        raise ValueError("Master illumination field has non-positive mean.")

    master = master / master_mean

    if output_master_npy is not None:
        output_master_npy = Path(output_master_npy)
        output_master_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_master_npy, master)
        print(f"Saved master illumination field to: {output_master_npy}")

    if output_master_preview is not None:
        save_preview_uint8(output_master_preview, master)
        print(f"Saved master illumination preview to: {output_master_preview}")

    return master


def apply_master_illumination_to_grayscale(
    img,
    master_field,
    epsilon=1e-6
):
    img_float = img.astype(np.float32)

    corrected = img_float / np.maximum(master_field, epsilon)

    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        corrected = np.clip(corrected, info.min, info.max).astype(img.dtype)
    else:
        corrected = corrected.astype(img.dtype)

    return corrected


def apply_master_illumination_to_color_luminance(
    img,
    master_field,
    epsilon=1e-6
):
    """
    Correct color image by applying the master field to the LAB luminance channel.
    OpenCV image convention is BGR.
    """

    if img.dtype != np.uint8:
        img_uint8 = normalize_to_uint8(img)
    else:
        img_uint8 = img.copy()

    lab = cv2.cvtColor(img_uint8[:, :, :3], cv2.COLOR_BGR2LAB)

    l_channel = lab[:, :, 0].astype(np.float32)

    corrected_l = l_channel / np.maximum(master_field, epsilon)

    corrected_l = np.clip(corrected_l, 0, 255).astype(np.uint8)

    lab[:, :, 0] = corrected_l

    corrected_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return corrected_bgr


def apply_master_illumination_to_image(
    img,
    master_field,
    epsilon=1e-6
):
    if img.ndim == 2:
        return apply_master_illumination_to_grayscale(
            img=img,
            master_field=master_field,
            epsilon=epsilon
        )

    if img.ndim == 3:
        return apply_master_illumination_to_color_luminance(
            img=img,
            master_field=master_field,
            epsilon=epsilon
        )

    raise ValueError(f"Unsupported image shape: {img.shape}")


def batch_apply_master_illumination(
    input_folder,
    output_folder,
    master_field,
    output_suffix="",
    image_extensions=IMAGE_EXTENSIONS
):
    """
    Apply one master illumination correction to all images in a folder.

    If output_suffix="", corrected images keep the same filenames, but they are
    saved to output_folder, not the input folder.

    If output_suffix="_corrected", files become tile_0001_corrected.tif, etc.
    """

    input_folder = Path(input_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    image_paths = collect_image_paths(input_folder, image_extensions=image_extensions)

    for i, image_path in enumerate(image_paths, start=1):
        print(f"Correcting {i}/{len(image_paths)}: {image_path.name}")

        img = read_image(image_path)

        if img.shape[:2] != master_field.shape:
            raise ValueError(
                f"Image shape mismatch for {image_path.name}. "
                f"Image shape is {img.shape[:2]}, master field shape is {master_field.shape}."
            )

        corrected = apply_master_illumination_to_image(
            img=img,
            master_field=master_field
        )

        output_name = f"{image_path.stem}{output_suffix}{image_path.suffix}"
        output_path = output_folder / output_name

        save_image(output_path, corrected)

    print(f"Done. Corrected images saved to: {output_folder}")


if __name__ == "__main__":
    raw_tiles_folder = r"E:\AA7075 RAM2 Maybe Etched\SquareDuct_T73\Top_Top\Scene_1\tiles_nonblank"

    corrected_tiles_folder = r"E:\AA7075 RAM2 Maybe Etched\SquareDuct_T73\Top_Top\Scene_1\tiles_nonblank_corrected"

    master_field_path = r"E:\AA7075 RAM2 Maybe Etched\SquareDuct_T73\Top_Top\Scene_1\tiles_nonblank_corrected\metadata\master_illumination.npy"

    master_preview_path = r"E:\AA7075 RAM2 Maybe Etched\SquareDuct_T73\Top_Top\Scene_1\tiles_nonblank_corrected\metadata\master_illumination_preview.png"

    # Set this to an integer to limit the number of images used.
    # Good starting values: 50, 100, or 200.
    # Set to None to use every image.
    max_images_for_master = 200

    master_field = build_master_illumination_field(
        input_folder=raw_tiles_folder,
        blur_sigma=75,
        output_master_npy=master_field_path,
        output_master_preview=master_preview_path,
        max_images=max_images_for_master
    )

    batch_apply_master_illumination(
        input_folder=raw_tiles_folder,
        output_folder=corrected_tiles_folder,
        master_field=master_field,
        output_suffix=""
    )