import csv
import math
from pathlib import Path

import cv2
import numpy as np

# =========================
# USER INPUTS
# =========================

# Vertical order:
# D = top
# C = upper-middle
# A = lower-middle
# B = bottom/reference

MOSAIC_D = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Top\Scene_1\column_raw_stitch.png"
MOSAIC_C = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Middle_2\Scene_1\column_raw_stitch.png"
MOSAIC_A = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Middle_1\Scene_1\column_raw_stitch.png"
MOSAIC_B = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Bottom\Scene_1\column_raw_stitch.png"

CSV_D = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Top\Scene_1\stitching\Zeiss_Upright_Scene_1_Brightfield_positions.csv"
CSV_C = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Middle_2\Scene_1\stitching\Zeiss_Upright_Scene_1_Brightfield_positions.csv"
CSV_A = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Middle_1\Scene_1\stitching\Zeiss_Upright_Scene_1_Brightfield_positions.csv"
CSV_B = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Bottom\Scene_1\stitching\Zeiss_Upright_Scene_1_Brightfield_positions.csv"

TILE_DIR_D = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Top\Scene_1\tiles_nonblank_corrected"
TILE_DIR_C = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Middle_2\Scene_1\tiles_nonblank_corrected"
TILE_DIR_A = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Middle_1\Scene_1\tiles_nonblank_corrected"
TILE_DIR_B = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Bottom\Scene_1\tiles_nonblank_corrected"

REGISTRATION_TILE_DIR_D = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Top\Scene_1\Column Downselect tiles"
REGISTRATION_TILE_DIR_C = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Middle_2\Scene_1\Column Downselect tiles"
REGISTRATION_TILE_DIR_A = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Middle_1\Scene_1\Column Downselect tiles"
REGISTRATION_TILE_DIR_B = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Middle_Bottom\Scene_1\Column Downselect tiles"

OUT_MOSAIC = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Four Part Full Middle Stitching\final_downscaled_full_mosaic.tif"
OUT_CSV = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Four Part Full Middle Stitching\combined_4part_tile_positions.csv"

OUT_PREVIEW_A_TO_B = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Four Part Full Middle Stitching\alignment_preview_A_to_B.png"
OUT_PREVIEW_C_TO_A = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Four Part Full Middle Stitching\alignment_preview_C_to_A.png"
OUT_PREVIEW_D_TO_C = r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Four Part Full Middle Stitching\alignment_preview_D_to_C.png"

FILENAME_COL = "tile_filename"
X_COL = "x_nom"
Y_COL = "y_nom"

OVERLAP_A_TO_B = 0.20
OVERLAP_C_TO_A = 0.60
OVERLAP_D_TO_C = 0.20

REGISTRATION_IMAGE_SCALE = 0.2
DOWNSCALE = 0.1

ORIGIN_FROM_INCLUDED_TILES_ONLY = True

A_MANUAL_X_OFFSET = 0.0
A_MANUAL_Y_OFFSET = 0.0

C_MANUAL_X_OFFSET = 0.0
C_MANUAL_Y_OFFSET = 0.0

D_MANUAL_X_OFFSET = 0.0
D_MANUAL_Y_OFFSET = 0.0


def load_gray_for_registration(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float32)
    img -= img.min()
    if img.max() > 0:
        img /= img.max()
    return (255 * img).astype(np.uint8)


def read_tile(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read tile: {path}")
    return img


def find_tile_in_folder(tile_dir, filename):
    tile_dir = Path(tile_dir)
    exact_path = tile_dir / filename
    if exact_path.exists():
        return exact_path

    stem = Path(filename).stem
    matches = list(tile_dir.glob(stem + ".*"))
    return matches[0] if matches else None


def read_tile_csv(csv_path, filename_col, x_col, y_col):
    rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "tile_filename": row[filename_col],
                "x_nom": float(row[x_col]),
                "y_nom": float(row[y_col]),
                "raw": row
            })
    return rows


def filter_rows_to_existing_tiles(rows, tile_dir):
    kept = []
    skipped = 0
    for row in rows:
        path = find_tile_in_folder(tile_dir, row["tile_filename"])
        if path is None:
            skipped += 1
            continue
        new_row = row.copy()
        new_row["tile_path"] = path
        kept.append(new_row)
    return kept, skipped


def get_csv_origin(rows):
    if len(rows) == 0:
        raise RuntimeError("Cannot compute origin from zero rows.")
    return float(min(r["x_nom"] for r in rows)), float(min(r["y_nom"] for r in rows))

def get_registration_origin_from_tile_dir(rows_all, registration_tile_dir):
    """
    Computes the CSV-coordinate origin of the tile subset used to make
    the registration/column-stitch mosaic.

    This is needed when estimating transforms from a downselected column
    but applying those transforms to all full-section tiles.
    """

    rows_reg_existing, skipped_reg = filter_rows_to_existing_tiles(
        rows_all,
        registration_tile_dir
    )

    if len(rows_reg_existing) == 0:
        raise RuntimeError(
            f"No registration/downselect tiles found in: {registration_tile_dir}"
        )

    origin_x, origin_y = get_csv_origin(rows_reg_existing)

    return origin_x, origin_y, len(rows_reg_existing), skipped_reg

def limit_keypoints_descriptors(kp, des, max_features):
    if des is None or kp is None:
        return kp, des

    if len(kp) <= max_features:
        return kp, des

    idx = np.argsort([k.response for k in kp])[::-1][:max_features]
    kp_limited = [kp[i] for i in idx]
    des_limited = des[idx, :]

    return kp_limited, des_limited


def estimate_upper_to_lower_transform(
    img_upper,
    img_lower,
    overlap_fraction=0.10,
    max_features_per_crop=20000
):
    h_u, w_u = img_upper.shape
    h_l, w_l = img_lower.shape

    band_u = int(h_u * overlap_fraction)
    band_l = int(h_l * overlap_fraction)

    y_u0 = h_u - band_u
    y_l0 = 0

    crop_u = img_upper[y_u0:h_u, :]
    crop_l = img_lower[y_l0:band_l, :]

    sift = cv2.SIFT_create(nfeatures=max_features_per_crop)

    kp_u, des_u = sift.detectAndCompute(crop_u, None)
    kp_l, des_l = sift.detectAndCompute(crop_l, None)

    if des_u is None or des_l is None:
        raise RuntimeError("Could not find enough features.")

    kp_u, des_u = limit_keypoints_descriptors(kp_u, des_u, max_features_per_crop)
    kp_l, des_l = limit_keypoints_descriptors(kp_l, des_l, max_features_per_crop)

    print(f"SIFT features upper crop: {len(kp_u)}")
    print(f"SIFT features lower crop: {len(kp_l)}")

    if len(kp_u) < 6 or len(kp_l) < 6:
        raise RuntimeError(
            f"Not enough SIFT features after limiting: upper={len(kp_u)}, lower={len(kp_l)}"
        )

    des_u = des_u.astype(np.float32)
    des_l = des_l.astype(np.float32)

    index_params = dict(
        algorithm=1,  # FLANN_INDEX_KDTREE
        trees=5
    )

    search_params = dict(
        checks=64
    )

    matcher = cv2.FlannBasedMatcher(index_params, search_params)
    matches = matcher.knnMatch(des_u, des_l, k=2)

    good = []

    for pair in matches:
        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 6:
        raise RuntimeError(f"Not enough good matches: {len(good)}")

    pts_u = np.float32([kp_u[m.queryIdx].pt for m in good])
    pts_l = np.float32([kp_l[m.trainIdx].pt for m in good])

    M_crop, inliers = cv2.estimateAffinePartial2D(
        pts_u,
        pts_l,
        method=cv2.RANSAC,
        ransacReprojThreshold=5.0
    )

    if M_crop is None:
        raise RuntimeError("Could not estimate transform.")

    R = M_crop[:, :2]
    t = M_crop[:, 2]

    offset_u = np.array([0, y_u0], dtype=np.float32)
    offset_l = np.array([0, y_l0], dtype=np.float32)

    t_global = t + offset_l - R @ offset_u

    M_global = np.zeros((2, 3), dtype=np.float32)
    M_global[:, :2] = R
    M_global[:, 2] = t_global

    dx = float(t_global[0])
    dy = float(t_global[1])
    theta_deg = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    scale = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    num_inliers = int(inliers.sum()) if inliers is not None else 0

    return M_global, dx, dy, theta_deg, scale, len(good), num_inliers

def convert_registration_transform_to_fullres_local(M_png, registration_scale):
    if registration_scale <= 0:
        raise ValueError("REGISTRATION_IMAGE_SCALE must be > 0.")
    M_full = M_png.copy().astype(np.float32)
    M_full[:, 2] /= registration_scale
    return M_full


def affine_to_3x3(M):
    H = np.eye(3, dtype=np.float32)
    H[:2, :] = M
    return H


def translation_3x3(tx, ty):
    return np.array([
        [1, 0, tx],
        [0, 1, ty],
        [0, 0, 1]
    ], dtype=np.float32)


def apply_homography_to_points(H, pts):
    pts = np.asarray(pts, dtype=np.float32)
    pts_h = np.column_stack([pts, np.ones(len(pts), dtype=np.float32)])
    out = pts_h @ H.T
    return out[:, :2]


def apply_homography_to_point(H, x, y):
    out = apply_homography_to_points(H, np.array([[x, y]], dtype=np.float32))
    return float(out[0, 0]), float(out[0, 1])


def get_tile_corners_global(x, y, w, h):
    return np.array([
        [x, y],
        [x + w, y],
        [x + w, y + h],
        [x, y + h]
    ], dtype=np.float32)


def save_alignment_preview(img_upper, img_lower, M_upper_to_lower_png, out_path):
    h_l, w_l = img_lower.shape
    warped_upper = cv2.warpAffine(img_upper, M_upper_to_lower_png, (w_l, h_l))

    preview = np.zeros((h_l, w_l, 3), dtype=np.uint8)
    preview[..., 1] = img_lower
    preview[..., 0] = warped_upper

    ok = cv2.imwrite(str(out_path), preview)
    if not ok:
        raise RuntimeError(f"Could not write preview: {out_path}")


def add_tiles_to_records(label, kind, rows_existing, H_global_to_b_global, tile_records, all_bounds):
    for row in rows_existing:
        path = row["tile_path"]
        img = read_tile(path)
        h, w = img.shape[:2]

        x = row["x_nom"]
        y = row["y_nom"]

        H_tile_to_ref = H_global_to_b_global @ translation_3x3(x, y)
        x_ref, y_ref = apply_homography_to_point(H_global_to_b_global, x, y)

        corners_global = get_tile_corners_global(x, y, w, h)
        corners_ref = apply_homography_to_points(H_global_to_b_global, corners_global)
        all_bounds.append(corners_ref)

        tile_records.append({
            "source_mosaic": label,
            "kind": kind,
            "tile_filename": row["tile_filename"],
            "tile_path": str(path),
            "tile_width_px": w,
            "tile_height_px": h,
            "x_nom_original": x,
            "y_nom_original": y,
            "x_ref": x_ref,
            "y_ref": y_ref,
            "H_tile_to_ref": H_tile_to_ref
        })


def build_outputs_4part(
    csv_d,
    csv_c,
    csv_a,
    csv_b,
    tile_dir_d,
    tile_dir_c,
    tile_dir_a,
    tile_dir_b,
    registration_tile_dir_d,
    registration_tile_dir_c,
    registration_tile_dir_a,
    registration_tile_dir_b,
    H_d_local_to_b_local,
    H_c_local_to_b_local,
    H_a_local_to_b_local,
    out_mosaic,
    out_csv,
    downscale,
    filename_col,
    x_col,
    y_col
):
    rows_d_all = read_tile_csv(csv_d, filename_col, x_col, y_col)
    rows_c_all = read_tile_csv(csv_c, filename_col, x_col, y_col)
    rows_a_all = read_tile_csv(csv_a, filename_col, x_col, y_col)
    rows_b_all = read_tile_csv(csv_b, filename_col, x_col, y_col)

    rows_d_existing, skipped_d = filter_rows_to_existing_tiles(rows_d_all, tile_dir_d)
    rows_c_existing, skipped_c = filter_rows_to_existing_tiles(rows_c_all, tile_dir_c)
    rows_a_existing, skipped_a = filter_rows_to_existing_tiles(rows_a_all, tile_dir_a)
    rows_b_existing, skipped_b = filter_rows_to_existing_tiles(rows_b_all, tile_dir_b)

    if len(rows_d_existing) == 0:
        raise RuntimeError("No D/top tiles found in TILE_DIR_D.")
    if len(rows_c_existing) == 0:
        raise RuntimeError("No C/upper-middle tiles found in TILE_DIR_C.")
    if len(rows_a_existing) == 0:
        raise RuntimeError("No A/lower-middle tiles found in TILE_DIR_A.")
    if len(rows_b_existing) == 0:
        raise RuntimeError("No B/bottom tiles found in TILE_DIR_B.")

    # These origins must correspond to the registration mosaics.
    # If registration was done on column/downselected stitched images, use
    # the column/downselect tile origins here, even though output uses all tiles.
    origin_d_x, origin_d_y, n_reg_d, skipped_reg_d = get_registration_origin_from_tile_dir(
        rows_d_all,
        registration_tile_dir_d
    )

    origin_c_x, origin_c_y, n_reg_c, skipped_reg_c = get_registration_origin_from_tile_dir(
        rows_c_all,
        registration_tile_dir_c
    )

    origin_a_x, origin_a_y, n_reg_a, skipped_reg_a = get_registration_origin_from_tile_dir(
        rows_a_all,
        registration_tile_dir_a
    )

    origin_b_x, origin_b_y, n_reg_b, skipped_reg_b = get_registration_origin_from_tile_dir(
        rows_b_all,
        registration_tile_dir_b
    )

    print(f"Skipped D/top tiles not found: {skipped_d}")
    print(f"Skipped C/upper-middle tiles not found: {skipped_c}")
    print(f"Skipped A/lower-middle tiles not found: {skipped_a}")
    print(f"Skipped B/bottom tiles not found: {skipped_b}")
    print()
    print("Registration/downselect tile counts:")
    print(f"  D/top:          {n_reg_d} registration tiles, skipped {skipped_reg_d}")
    print(f"  C/upper-middle: {n_reg_c} registration tiles, skipped {skipped_reg_c}")
    print(f"  A/lower-middle: {n_reg_a} registration tiles, skipped {skipped_reg_a}")
    print(f"  B/bottom:       {n_reg_b} registration tiles, skipped {skipped_reg_b}")
    print()
    print(f"D origin used: ({origin_d_x:.3f}, {origin_d_y:.3f})")
    print(f"C origin used: ({origin_c_x:.3f}, {origin_c_y:.3f})")
    print(f"A origin used: ({origin_a_x:.3f}, {origin_a_y:.3f})")
    print(f"B origin used: ({origin_b_x:.3f}, {origin_b_y:.3f})")

    H_b_global_to_b_global = np.eye(3, dtype=np.float32)

    H_a_global_to_b_global = (
        translation_3x3(origin_b_x + A_MANUAL_X_OFFSET, origin_b_y + A_MANUAL_Y_OFFSET)
        @ H_a_local_to_b_local
        @ translation_3x3(-origin_a_x, -origin_a_y)
    )

    H_c_global_to_b_global = (
        translation_3x3(origin_b_x + C_MANUAL_X_OFFSET, origin_b_y + C_MANUAL_Y_OFFSET)
        @ H_c_local_to_b_local
        @ translation_3x3(-origin_c_x, -origin_c_y)
    )

    H_d_global_to_b_global = (
        translation_3x3(origin_b_x + D_MANUAL_X_OFFSET, origin_b_y + D_MANUAL_Y_OFFSET)
        @ H_d_local_to_b_local
        @ translation_3x3(-origin_d_x, -origin_d_y)
    )

    tile_records = []
    all_bounds = []

    add_tiles_to_records(
        "D_top_transformed_to_B",
        "D",
        rows_d_existing,
        H_d_global_to_b_global,
        tile_records,
        all_bounds
    )

    add_tiles_to_records(
        "C_upper_middle_transformed_to_B",
        "C",
        rows_c_existing,
        H_c_global_to_b_global,
        tile_records,
        all_bounds
    )

    add_tiles_to_records(
        "A_lower_middle_transformed_to_B",
        "A",
        rows_a_existing,
        H_a_global_to_b_global,
        tile_records,
        all_bounds
    )

    add_tiles_to_records(
        "B_bottom_reference",
        "B",
        rows_b_existing,
        H_b_global_to_b_global,
        tile_records,
        all_bounds
    )

    finish_outputs(tile_records, all_bounds, out_mosaic, out_csv, downscale)


def finish_outputs(tile_records, all_bounds, out_mosaic, out_csv, downscale):
    print(f"Tiles included total: {len(tile_records)}")

    all_bounds = np.vstack(all_bounds)

    min_x = float(np.floor(all_bounds[:, 0].min()))
    min_y = float(np.floor(all_bounds[:, 1].min()))
    max_x = float(np.ceil(all_bounds[:, 0].max()))
    max_y = float(np.ceil(all_bounds[:, 1].max()))

    out_w = int(math.ceil((max_x - min_x) * downscale))
    out_h = int(math.ceil((max_y - min_y) * downscale))

    if out_w <= 0 or out_h <= 0:
        raise RuntimeError(f"Invalid output size: {out_w} x {out_h}")

    print()
    print("Output mosaic bounds full-res:")
    print(f"  x: {min_x:.3f} to {max_x:.3f}")
    print(f"  y: {min_y:.3f} to {max_y:.3f}")
    print(f"Output mosaic size downscaled: {out_w} x {out_h}")

    H_ref_to_canvas = translation_3x3(-min_x, -min_y)
    H_ref_to_canvas[0, :] *= downscale
    H_ref_to_canvas[1, :] *= downscale

    for rec in tile_records:
        H_tile_to_ref = rec["H_tile_to_ref"]
        H_tile_to_canvas = H_ref_to_canvas @ H_tile_to_ref
        rec["H_tile_to_canvas"] = H_tile_to_canvas

        rec["x_canvas_downscaled"] = float(H_tile_to_canvas[0, 2])
        rec["y_canvas_downscaled"] = float(H_tile_to_canvas[1, 2])

        rec["tile_to_ref_m00"] = float(H_tile_to_ref[0, 0])
        rec["tile_to_ref_m01"] = float(H_tile_to_ref[0, 1])
        rec["tile_to_ref_m02"] = float(H_tile_to_ref[0, 2])
        rec["tile_to_ref_m10"] = float(H_tile_to_ref[1, 0])
        rec["tile_to_ref_m11"] = float(H_tile_to_ref[1, 1])
        rec["tile_to_ref_m12"] = float(H_tile_to_ref[1, 2])

        rec["tile_to_canvas_m00"] = float(H_tile_to_canvas[0, 0])
        rec["tile_to_canvas_m01"] = float(H_tile_to_canvas[0, 1])
        rec["tile_to_canvas_m02"] = float(H_tile_to_canvas[0, 2])
        rec["tile_to_canvas_m10"] = float(H_tile_to_canvas[1, 0])
        rec["tile_to_canvas_m11"] = float(H_tile_to_canvas[1, 1])
        rec["tile_to_canvas_m12"] = float(H_tile_to_canvas[1, 2])

        w = rec["tile_width_px"]
        h = rec["tile_height_px"]

        local_corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        canvas_corners = apply_homography_to_points(H_tile_to_canvas, local_corners)

        rec["corner_tl_x_canvas"] = float(canvas_corners[0, 0])
        rec["corner_tl_y_canvas"] = float(canvas_corners[0, 1])
        rec["corner_tr_x_canvas"] = float(canvas_corners[1, 0])
        rec["corner_tr_y_canvas"] = float(canvas_corners[1, 1])
        rec["corner_br_x_canvas"] = float(canvas_corners[2, 0])
        rec["corner_br_y_canvas"] = float(canvas_corners[2, 1])
        rec["corner_bl_x_canvas"] = float(canvas_corners[3, 0])
        rec["corner_bl_y_canvas"] = float(canvas_corners[3, 1])

        rec["ref_min_x"] = min_x
        rec["ref_min_y"] = min_y
        rec["ref_max_x"] = max_x
        rec["ref_max_y"] = max_y
        rec["downscale"] = downscale
        rec["out_width_px"] = out_w
        rec["out_height_px"] = out_h

    fieldnames = [
        "source_mosaic", "kind", "tile_filename", "tile_path",
        "tile_width_px", "tile_height_px",
        "x_nom_original", "y_nom_original",
        "x_ref", "y_ref",
        "x_canvas_downscaled", "y_canvas_downscaled",
        "tile_to_ref_m00", "tile_to_ref_m01", "tile_to_ref_m02",
        "tile_to_ref_m10", "tile_to_ref_m11", "tile_to_ref_m12",
        "tile_to_canvas_m00", "tile_to_canvas_m01", "tile_to_canvas_m02",
        "tile_to_canvas_m10", "tile_to_canvas_m11", "tile_to_canvas_m12",
        "corner_tl_x_canvas", "corner_tl_y_canvas",
        "corner_tr_x_canvas", "corner_tr_y_canvas",
        "corner_br_x_canvas", "corner_br_y_canvas",
        "corner_bl_x_canvas", "corner_bl_y_canvas",
        "ref_min_x", "ref_min_y", "ref_max_x", "ref_max_y",
        "downscale", "out_width_px", "out_height_px"
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in tile_records:
            writer.writerow({k: rec[k] for k in fieldnames})

    print(f"Saved enhanced combined CSV with affine transforms: {out_csv}")

    first_img = read_tile(tile_records[0]["tile_path"])
    dtype = first_img.dtype
    is_color = first_img.ndim == 3

    if is_color:
        accum = np.zeros((out_h, out_w, first_img.shape[2]), dtype=np.float32)
    else:
        accum = np.zeros((out_h, out_w), dtype=np.float32)

    weight = np.zeros((out_h, out_w), dtype=np.float32)

    for i, rec in enumerate(tile_records, start=1):
        img = read_tile(rec["tile_path"])
        h, w = img.shape[:2]

        M_tile_to_canvas = rec["H_tile_to_canvas"][:2, :]

        warped = cv2.warpAffine(
            img,
            M_tile_to_canvas,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        mask_src = np.ones((h, w), dtype=np.uint8) * 255
        mask = cv2.warpAffine(
            mask_src,
            M_tile_to_canvas,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        mask_f = (mask > 0).astype(np.float32)

        if warped.ndim == 3:
            accum += warped.astype(np.float32) * mask_f[..., None]
        else:
            accum += warped.astype(np.float32) * mask_f

        weight += mask_f

        if i % 50 == 0:
            print(f"Placed {i}/{len(tile_records)} tiles")

    valid = weight > 0

    if is_color:
        output = np.zeros_like(accum)
        output[valid, :] = accum[valid, :] / weight[valid, None]
    else:
        output = np.zeros_like(accum)
        output[valid] = accum[valid] / weight[valid]

    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        output = np.clip(output, info.min, info.max).astype(dtype)
    else:
        output = output.astype(dtype)

    ok = cv2.imwrite(str(out_mosaic), output)
    if not ok:
        raise RuntimeError(f"Could not write output mosaic: {out_mosaic}")

    print(f"Saved final downscaled mosaic: {out_mosaic}")


def print_transform_report(name, M_png, M_full, dx_png, dy_png, theta, scale, n_matches, n_inliers):
    print()
    print("=" * 60)
    print(name)
    print("=" * 60)
    print("PNG-space transform:")
    print(M_png)
    print()
    print(f"dx PNG: {dx_png:.3f}")
    print(f"dy PNG: {dy_png:.3f}")
    print()
    print("Full-res local transform:")
    print(M_full)
    print()
    print(f"dx full-res local: {M_full[0, 2]:.3f}")
    print(f"dy full-res local: {M_full[1, 2]:.3f}")
    print(f"rotation: {theta:.6f} deg")
    print(f"scale estimate: {scale:.8f}")
    print(f"good matches: {n_matches}")
    print(f"inliers: {n_inliers}")


def main():
    Path(OUT_MOSAIC).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PREVIEW_A_TO_B).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PREVIEW_C_TO_A).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PREVIEW_D_TO_C).parent.mkdir(parents=True, exist_ok=True)

    img_d = load_gray_for_registration(MOSAIC_D)
    img_c = load_gray_for_registration(MOSAIC_C)
    img_a = load_gray_for_registration(MOSAIC_A)
    img_b = load_gray_for_registration(MOSAIC_B)

    M_a_to_b_png, dx_ab, dy_ab, theta_ab, scale_ab, matches_ab, inliers_ab = estimate_upper_to_lower_transform(
        img_a,
        img_b,
        overlap_fraction=OVERLAP_A_TO_B
    )

    M_c_to_a_png, dx_ca, dy_ca, theta_ca, scale_ca, matches_ca, inliers_ca = estimate_upper_to_lower_transform(
        img_c,
        img_a,
        overlap_fraction=OVERLAP_C_TO_A
    )

    M_d_to_c_png, dx_dc, dy_dc, theta_dc, scale_dc, matches_dc, inliers_dc = estimate_upper_to_lower_transform(
        img_d,
        img_c,
        overlap_fraction=OVERLAP_D_TO_C
    )

    M_a_to_b_fullres_local = convert_registration_transform_to_fullres_local(
        M_a_to_b_png,
        REGISTRATION_IMAGE_SCALE
    )

    M_c_to_a_fullres_local = convert_registration_transform_to_fullres_local(
        M_c_to_a_png,
        REGISTRATION_IMAGE_SCALE
    )

    M_d_to_c_fullres_local = convert_registration_transform_to_fullres_local(
        M_d_to_c_png,
        REGISTRATION_IMAGE_SCALE
    )

    H_a_local_to_b_local = affine_to_3x3(M_a_to_b_fullres_local)
    H_c_local_to_a_local = affine_to_3x3(M_c_to_a_fullres_local)
    H_d_local_to_c_local = affine_to_3x3(M_d_to_c_fullres_local)

    H_c_local_to_b_local = H_a_local_to_b_local @ H_c_local_to_a_local
    H_d_local_to_b_local = H_a_local_to_b_local @ H_c_local_to_a_local @ H_d_local_to_c_local

    print_transform_report(
        "A lower-middle -> B bottom/reference",
        M_a_to_b_png,
        M_a_to_b_fullres_local,
        dx_ab,
        dy_ab,
        theta_ab,
        scale_ab,
        matches_ab,
        inliers_ab
    )

    print_transform_report(
        "C upper-middle -> A lower-middle",
        M_c_to_a_png,
        M_c_to_a_fullres_local,
        dx_ca,
        dy_ca,
        theta_ca,
        scale_ca,
        matches_ca,
        inliers_ca
    )

    print_transform_report(
        "D top -> C upper-middle",
        M_d_to_c_png,
        M_d_to_c_fullres_local,
        dx_dc,
        dy_dc,
        theta_dc,
        scale_dc,
        matches_dc,
        inliers_dc
    )

    print()
    print("=" * 60)
    print("Chained C local -> B local transform")
    print("=" * 60)
    print(H_c_local_to_b_local)

    print()
    print("=" * 60)
    print("Chained D local -> B local transform")
    print("=" * 60)
    print(H_d_local_to_b_local)

    save_alignment_preview(img_a, img_b, M_a_to_b_png, OUT_PREVIEW_A_TO_B)
    print(f"Saved A->B alignment preview: {OUT_PREVIEW_A_TO_B}")

    save_alignment_preview(img_c, img_a, M_c_to_a_png, OUT_PREVIEW_C_TO_A)
    print(f"Saved C->A alignment preview: {OUT_PREVIEW_C_TO_A}")

    save_alignment_preview(img_d, img_c, M_d_to_c_png, OUT_PREVIEW_D_TO_C)
    print(f"Saved D->C alignment preview: {OUT_PREVIEW_D_TO_C}")

    build_outputs_4part(
        csv_d=CSV_D,
        csv_c=CSV_C,
        csv_a=CSV_A,
        csv_b=CSV_B,
        tile_dir_d=TILE_DIR_D,
        tile_dir_c=TILE_DIR_C,
        tile_dir_a=TILE_DIR_A,
        tile_dir_b=TILE_DIR_B,
        registration_tile_dir_d=REGISTRATION_TILE_DIR_D,
        registration_tile_dir_c=REGISTRATION_TILE_DIR_C,
        registration_tile_dir_a=REGISTRATION_TILE_DIR_A,
        registration_tile_dir_b=REGISTRATION_TILE_DIR_B,
        H_d_local_to_b_local=H_d_local_to_b_local,
        H_c_local_to_b_local=H_c_local_to_b_local,
        H_a_local_to_b_local=H_a_local_to_b_local,
        out_mosaic=OUT_MOSAIC,
        out_csv=OUT_CSV,
        downscale=DOWNSCALE,
        filename_col=FILENAME_COL,
        x_col=X_COL,
        y_col=Y_COL
    )


if __name__ == "__main__":
    main()