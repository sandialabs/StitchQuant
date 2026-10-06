from __future__ import annotations

import csv
import logging
import math
import sys
import time
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from functools import singledispatch
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple, Union
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

import cv2
import numpy as np
import numpy.typing as npt
import pandas as pd
import skimage
import tifffile as tiff
from PIL import Image
from aicspylibczi import CziFile
from scipy.optimize import least_squares
from scipy.ndimage import laplace
from skimage import exposure
from skimage.metrics import (
    mean_squared_error,
    structural_similarity,
)
from skimage.registration import phase_cross_correlation


# =============================================================================
# USER INPUTS
# Edit these before running
# =============================================================================

# ---- Main paths ----
CZI_PATH = Path(r"E:\AA7075 RAM2 Maybe Etched\Square_Duct_T73_Middle_Top.czi")
OUT_DIR = Path(r"E:\AA7075 RAM2 Maybe Etched\SquareDuct_T73\Middle_Top")
FORCE_OVERWRITE_OUT_DIR = True  # allows using existing OUT_DIR; does not delete files

# ---- Workflow toggles ----
RUN_EXPORT_FROM_CZI = True        # Step 1: pull non-blank tiles from CZI and write nominal CSV
RUN_ALIGNMENT_AND_MOSAIC = True   # Step 2: align exported tiles and save mosaic
BLEND_MOSAIC = True                # blend mosaic or not
SAVE_ALIGNED_STITCH = False        # save aligned stitch?
RUN_MASKS_AND_BOUNDARIES = True    # Step 3: make masks/boundaries on individual nonblank tiles. 
                                   # If only masking, ensure out_dir is the directory where the nonblank tiles are saved and set SCENES_TO_PROCESS explicitly

# ---- Step 3: which outer tile edges should receive real masking ----
MASK_TOP_EDGE_TILES = True
MASK_BOTTOM_EDGE_TILES = False
MASK_LEFT_EDGE_TILES = True
MASK_RIGHT_EDGE_TILES = True

# ---- Scene selection ----
# Use None to process all scenes, or a list like [1, 3, 5]
# If RUN_EXPORT_FROM_CZI=False, please set SCENES_TO_PROCESS explicitly, e.g. [1] or [1,2,3].
SCENES_TO_PROCESS = None

# ---- Naming ----
SCENE_PREFIX = "Scene"
CHANNEL = "Brightfield"
SOURCE_NAME = "Zeiss_Upright"

# ---- Step 1: blank filtering ----
STD_THRESH = 500.0
PRANGE_THRESH = 1000.0
P_LOW = 1.0
P_HIGH = 99.0

# ---- Step 1: export options ----
SAVE_TILES = True
SAVE_NOMINAL_STITCH = False
SAVE_CSV_LAYOUT = True
VERBOSE = True

# ---- Step 2: pairwise alignment ----
N_THREADS = 8
CORR_THRESHOLD = 0.5
UPSAMPLE_FACTOR = 10
N_PATCHES = 3
RELATIVE_THRESHOLD = 2.0   # retained for compatibility, not used in new solver
ABSOLUTE_THRESHOLD = np.inf  # retained for compatibility, not used in new solver
ANCHOR_ZERO = True
OUTLIER_SIGMA = 3.0
MAX_OUTLIER_ITERS = 5
MIN_OVERLAP_FRACTION = 0.0

# ---- Match stitching_diagnostics behavior ----
EXCLUDE_DIAGONAL_PAIRS = True
PAIR_AXIS_TOLERANCE_PX = 5.0

# ---- Step 3: wire mask / boundary extraction on individual nonblank tiles ----
MASK_THRESHOLD_VALUE = 4000
MASK_MIN_LARGEST_BACKGROUND_AREA = 1000
MASK_CLOSE_ITERATIONS = 1
MASK_INPUT_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")

# Retained for compatibility; no longer used by exterior detection logic below.
EXTERIOR_NEIGHBOR_TOLERANCE = 5.0

# ---- Step 3: output folder names inside each scene folder ----
MASK_OUTPUT_FOLDER_NAME = "Masked Tiles"
BOUNDARY_OUTPUT_FOLDER_NAME = "Boundaries"
OVERLAY_OUTPUT_FOLDER_NAME = "Overlays"


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
console = Console()


# =============================================================================
# Shared data structures
# =============================================================================
class TilePosition(NamedTuple):
    x: float
    y: float


class TileMetadata(NamedTuple):
    channel: str
    czi_fname: str
    scene: str


class TileStack(NamedTuple):
    data: npt.NDArray
    positions: List[TilePosition]
    metadata: TileMetadata
    m_indices: List[int]

    def __eq__(self, other):
        if not isinstance(other, TileStack):
            return False
        return (
            np.array_equal(self.data, other.data)
            and self.positions == other.positions
            and self.metadata == other.metadata
            and self.m_indices == other.m_indices
        )


class Mosaic(NamedTuple):
    data: npt.NDArray
    positions: List[TilePosition]
    metadata: TileMetadata

    def __eq__(self, other):
        if not isinstance(other, Mosaic):
            return False
        return (
            np.array_equal(self.data, other.data)
            and self.positions == other.positions
            and self.metadata == other.metadata
        )


@dataclass
class BlankFilterConfig:
    std_thresh: float
    prange_thresh: float
    p_low: float
    p_high: float


@dataclass
class StepResult:
    name: str
    seconds: float
    success: bool
    details: str = ""


# =============================================================================
# Console helpers
# =============================================================================
class Spinner:
    def __init__(self, message: str):
        self.message = message
        self.progress = None
        self.task_id = None

    def start(self):
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            transient=True,
            console=console,
        )
        self.progress.start()
        self.task_id = self.progress.add_task(self.message, total=None)

    def stop(self, final_message: str | None = None):
        if self.progress is not None:
            self.progress.stop()
        if final_message is not None:
            console.print(final_message)


def format_seconds(seconds: float) -> str:
    return (
        f"{seconds:0.2f} s | "
        f"{seconds / 60:0.2f} min | "
        f"{seconds / 3600:0.4f} hr"
    )


@contextmanager
def suppress_stdout_stderr_and_info_logs():
    saved_stdout = sys.stdout
    saved_stderr = sys.stderr
    saved_disable_level = logging.root.manager.disable

    devnull = open(os.devnull, "w")
    try:
        sys.stdout = devnull
        sys.stderr = devnull
        logging.disable(logging.INFO)
        yield
    finally:
        logging.disable(saved_disable_level)
        sys.stdout = saved_stdout
        sys.stderr = saved_stderr
        devnull.close()


def run_step_with_spinner(step_name: str, func, *args, suppress_output: bool = True, **kwargs):
    spinner = Spinner(step_name)
    tic = time.perf_counter()
    spinner.start()
    try:
        if suppress_output:
            with suppress_stdout_stderr_and_info_logs():
                result = func(*args, **kwargs)
        else:
            result = func(*args, **kwargs)

        elapsed = time.perf_counter() - tic
        spinner.stop(f"{step_name} ... done ({format_seconds(elapsed)})")
        return result, StepResult(name=step_name, seconds=elapsed, success=True)
    except Exception as e:
        elapsed = time.perf_counter() - tic
        spinner.stop(f"{step_name} ... FAILED after {format_seconds(elapsed)}")
        raise e


# =============================================================================
# Step 1 utilities
# =============================================================================
def assert_out_dir_safe(out_dir: Path, *, force: bool) -> None:
    if out_dir.exists() and out_dir.is_file():
        raise RuntimeError(f"OUT_DIR points to a file, not a folder: {out_dir}")

    if out_dir.exists() and out_dir.is_dir():
        try:
            next(out_dir.iterdir())
            has_contents = True
        except StopIteration:
            has_contents = False

        if has_contents and not force:
            raise RuntimeError(
                f"Refusing to run: OUT_DIR already contains files/folders:\n  {out_dir}\n"
                "Set FORCE_OVERWRITE_OUT_DIR=True to proceed (no files will be deleted), "
                "or choose a new empty OUT_DIR."
            )


def to_rgb_image(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1)

    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        return arr[..., :3]

    if arr.ndim == 3 and arr.shape[0] in (3, 4):
        return np.moveaxis(arr[:3, ...], 0, -1)

    arr2 = np.squeeze(arr)
    if arr2.shape != arr.shape:
        return to_rgb_image(arr2)

    raise ValueError(f"Unsupported array shape for RGB conversion: {arr.shape}")


def rgb_to_gray_f32(rgb: np.ndarray) -> np.ndarray:
    rgbf = rgb.astype(np.float32)
    return (
        0.2989 * rgbf[..., 0] + 0.5870 * rgbf[..., 1] + 0.1140 * rgbf[..., 2]
    ).astype(np.float32)


def rgb_to_gray_u16(rgb: np.ndarray) -> np.ndarray:
    g = rgb_to_gray_f32(rgb)
    return np.clip(g, 0, np.iinfo(np.uint16).max).astype(np.uint16)


def is_blank(gray_f32: np.ndarray, cfg: BlankFilterConfig) -> tuple[bool, dict]:
    std = float(np.std(gray_f32))
    p1 = float(np.percentile(gray_f32, cfg.p_low))
    p99 = float(np.percentile(gray_f32, cfg.p_high))
    prange = p99 - p1
    blank = (std < cfg.std_thresh) or (prange < cfg.prange_thresh)
    return blank, {"std": std, "p1": p1, "p99": p99, "prange": prange}


def texture_score_var_laplace(img_yx: np.ndarray) -> float:
    img = img_yx.astype(np.float32)
    return float(np.var(laplace(img)))


def export_scene_tiles_and_nominal_csv(
    czi: CziFile,
    scene_idx_1based: int,
    out_dir: Path,
    scene_prefix: str,
    filter_cfg: BlankFilterConfig,
    save_tiles: bool,
    save_csv_layout: bool,
    save_nominal_stitch: bool,
) -> tuple[Path, Path]:
    s_for_read = scene_idx_1based - 1
    scene_dir = out_dir / f"{scene_prefix}_{scene_idx_1based}"
    tiles_dir = scene_dir / "tiles_nonblank"
    csv_path = scene_dir / "tile_positions_nominal.csv"

    scene_dir.mkdir(parents=True, exist_ok=True)
    if save_tiles:
        tiles_dir.mkdir(parents=True, exist_ok=True)

    dims_list = czi.get_dims_shape()
    if not isinstance(dims_list, (list, tuple)):
        dims_list = [dims_list]
    scene_dims = dims_list[s_for_read]

    if "M" not in scene_dims:
        raise ValueError(f"Scene {scene_idx_1based} has no 'M' dimension: {scene_dims}")

    m_start, m_size = scene_dims["M"]

    kept_rows = []
    kept_for_nominal_stitch: list[tuple[int, float, float, np.ndarray]] = []

    for m in range(m_start, m_start + m_size):
        arr, _ = czi.read_image(S=s_for_read, M=m)
        arr = np.squeeze(arr)

        rgb = to_rgb_image(arr)
        gray_u16 = rgb_to_gray_u16(rgb)
        gray_f32 = gray_u16.astype(np.float32)

        blank, _ = is_blank(gray_f32, filter_cfg)
        if blank:
            continue

        bbox = czi.get_mosaic_tile_bounding_box(M=m, S=s_for_read)
        x, y = float(bbox.x), float(bbox.y)
        h, w = gray_u16.shape

        if save_tiles:
            out_tile = tiles_dir / f"tile_{m:04d}.tif"
            tiff.imwrite(str(out_tile), gray_u16)

        kept_rows.append((s_for_read, m, x, y, w, h))
        kept_for_nominal_stitch.append((m, x, y, gray_u16))

    if not kept_rows:
        raise ValueError(f"All tiles were blank for scene {scene_idx_1based}")

    if save_csv_layout:
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["scene", "m_index", "x_nom", "y_nom", "tile_w", "tile_h"])
            for row in sorted(kept_rows, key=lambda rr: (rr[3], rr[2])):
                writer.writerow(row)

    if save_nominal_stitch:
        xs = [x for _, x, _, _ in kept_for_nominal_stitch]
        ys = [y for _, _, y, _ in kept_for_nominal_stitch]
        ws = [img.shape[1] for _, _, _, img in kept_for_nominal_stitch]
        hs = [img.shape[0] for _, _, _, img in kept_for_nominal_stitch]

        min_x = min(xs)
        min_y = min(ys)
        max_x = max(x + w for (_, x, y, img), w in zip(kept_for_nominal_stitch, ws))
        max_y = max(y + h for (_, x, y, img), h in zip(kept_for_nominal_stitch, hs))

        out_w = int(max_x - min_x)
        out_h = int(max_y - min_y)

        canvas = np.zeros((out_h, out_w), dtype=kept_for_nominal_stitch[0][3].dtype)

        for _, x, y, gray in kept_for_nominal_stitch:
            yy = int(round(y - min_y))
            xx = int(round(x - min_x))
            h, w = gray.shape
            canvas[yy:yy + h, xx:xx + w] = gray

        stitched_path = scene_dir / "stitched_nonblank_nominal.tif"
        tiff.imwrite(str(stitched_path), canvas)

    return tiles_dir, csv_path


# =============================================================================
# Step 2 utilities
# =============================================================================
def reshape_tile_data(data: npt.NDArray) -> npt.NDArray:
    data = np.squeeze(data)
    data_shape = data.shape
    if data_shape[-1] == 3:
        if len(data_shape) == 3:
            data = np.expand_dims(data, axis=0)
    else:
        if len(data_shape) == 2:
            data = np.expand_dims(data, axis=0)
    return data


def load_tile_image(tile_path: Path) -> npt.NDArray:
    if not tile_path.is_file():
        raise FileNotFoundError(f"Tile file not found: {tile_path}")
    return skimage.io.imread(tile_path)


def tilestack_from_folder_and_csv(
    tile_dir: Path,
    positions_csv: Path,
    channel: str,
    scene: str,
    czi_fname: str,
) -> TileStack:
    if not isinstance(tile_dir, Path):
        tile_dir = Path(tile_dir)
    if not isinstance(positions_csv, Path):
        positions_csv = Path(positions_csv)

    if not tile_dir.is_dir():
        raise ValueError(f"tile_dir is not a directory: {tile_dir}")
    if not positions_csv.is_file():
        raise ValueError(f"positions_csv is not a file: {positions_csv}")

    tile_arrays = []
    tile_positions = []
    tile_m_indices = []

    with open(positions_csv, "r", newline="") as f:
        reader = csv.DictReader(f)

        required_cols = {"m_index", "x_nom", "y_nom"}
        if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"CSV must contain columns {required_cols}, found {reader.fieldnames}"
            )

        for row in reader:
            m_index = int(row["m_index"])
            tile_fname = f"tile_{m_index:04d}.tif"
            x = float(row["x_nom"])
            y = float(row["y_nom"])

            tile_path = tile_dir / tile_fname
            tile_img = load_tile_image(tile_path)

            tile_arrays.append(tile_img)
            tile_positions.append(TilePosition(x=x, y=y))
            tile_m_indices.append(m_index)

    if not tile_arrays:
        raise ValueError(f"No tiles found from CSV: {positions_csv}")

    first_shape = tile_arrays[0].shape
    for i, arr in enumerate(tile_arrays):
        if arr.shape != first_shape:
            raise ValueError(
                f"Tile shape mismatch at index {i}: expected {first_shape}, got {arr.shape}"
            )

    data = np.stack(tile_arrays, axis=0)
    data = reshape_tile_data(data)

    return TileStack(
        data=data,
        positions=tile_positions,
        metadata=TileMetadata(
            channel=channel,
            czi_fname=czi_fname,
            scene=scene,
        ),
        m_indices=tile_m_indices,
    )


def preprocess_overlap_for_registration(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)

    lo = np.percentile(img, 2)
    hi = np.percentile(img, 98)

    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        out = np.zeros_like(img, dtype=np.float32)
    else:
        out = exposure.rescale_intensity(
            img,
            in_range=(lo, hi),
            out_range=(0, 1),
        ).astype(np.float32)

    out = exposure.equalize_adapthist(out, clip_limit=0.25).astype(np.float32)
    return out


def classify_pair_type(dx_nom: float, dy_nom: float, axis_tolerance_px: float = 5.0) -> str:
    if abs(dy_nom) <= axis_tolerance_px:
        return "horizontal"
    elif abs(dx_nom) <= axis_tolerance_px:
        return "vertical"
    else:
        return "diagonal"


def safe_ssim(a: np.ndarray, b: np.ndarray) -> float:
    data_range = float(max(a.max(), b.max()) - min(a.min(), b.min()))
    if data_range <= 0:
        return np.nan
    try:
        return float(structural_similarity(a, b, data_range=data_range))
    except Exception:
        return np.nan


def evaluate_patch_metrics(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": float(math.sqrt(mean_squared_error(a, b))),
        "ssim": float(safe_ssim(a, b)),
    }


def find_overlapping_pairs(
    offsets: npt.NDArray[np.float64],
    shapes: npt.NDArray[np.int64],
    min_overlap_fraction: float = 0.0,
) -> List[Tuple[int, int]]:
    n_tiles = offsets.shape[0]
    pairs: List[Tuple[int, int]] = []

    for i in range(n_tiles):
        xi, yi = offsets[i]
        wi, hi = shapes[i]
        for j in range(i + 1, n_tiles):
            xj, yj = offsets[j]
            wj, hj = shapes[j]

            x_overlap = min(xi + wi, xj + wj) - max(xi, xj)
            y_overlap = min(yi + hi, yj + hj) - max(yi, yj)

            if x_overlap <= 0 or y_overlap <= 0:
                continue

            overlap_area = x_overlap * y_overlap
            min_tile_area = min(wi * hi, wj * hj)

            if min_tile_area <= 0:
                continue

            frac = overlap_area / min_tile_area
            if frac >= min_overlap_fraction:
                pairs.append((i, j))

    return pairs


def _estimate_pair_worker(args):
    (
        i,
        j,
        m_index_i,
        m_index_j,
        Ai,
        Bi,
        xi,
        yi,
        xj,
        yj,
        wi,
        hi,
        wj,
        hj,
        upsample_factor,
        corr_threshold,
        n_patches,
        axis_tolerance_px,
    ) = args

    if Ai.ndim == 3:
        Ai = Ai[..., 0]
    if Bi.ndim == 3:
        Bi = Bi[..., 0]

    Ai = Ai.astype(np.float32)
    Bi = Bi.astype(np.float32)

    dx_nom = float(xj - xi)
    dy_nom = float(yj - yi)
    pair_type = classify_pair_type(dx_nom, dy_nom, axis_tolerance_px=axis_tolerance_px)

    xi_r = int(round(xi))
    yi_r = int(round(yi))
    xj_r = int(round(xj))
    yj_r = int(round(yj))

    x0 = max(xi_r, xj_r)
    y0 = max(yi_r, yj_r)
    x1 = min(xi_r + wi, xj_r + wj)
    y1 = min(yi_r + hi, yj_r + hj)

    if x1 <= x0 or y1 <= y0:
        return {
            "tile_i_idx": i,
            "tile_j_idx": j,
            "tile_i_m": m_index_i,
            "tile_j_m": m_index_j,
            "accepted": False,
            "reason": "no_overlap_after_rounding",
            "pair_type": pair_type,
            "dx_nom_j_minus_i": dx_nom,
            "dy_nom_j_minus_i": dy_nom,
        }

    overlap_w = x1 - x0
    overlap_h = y1 - y0

    roi_i = Ai[(y0 - yi_r):(y1 - yi_r), (x0 - xi_r):(x1 - xi_r)]
    roi_j = Bi[(y0 - yj_r):(y1 - yj_r), (x0 - xj_r):(x1 - xj_r)]

    roi_i = preprocess_overlap_for_registration(roi_i)
    roi_j = preprocess_overlap_for_registration(roi_j)

    if roi_i.size == 0 or roi_j.size == 0 or roi_i.shape != roi_j.shape:
        return {
            "tile_i_idx": i,
            "tile_j_idx": j,
            "tile_i_m": m_index_i,
            "tile_j_m": m_index_j,
            "accepted": False,
            "reason": "invalid_roi",
            "pair_type": pair_type,
            "overlap_w": overlap_w,
            "overlap_h": overlap_h,
            "dx_nom_j_minus_i": dx_nom,
            "dy_nom_j_minus_i": dy_nom,
        }

    shift_rc, _, _ = phase_cross_correlation(
        roi_i,
        roi_j,
        upsample_factor=upsample_factor
    )

    dy = float(shift_rc[0])
    dx = float(shift_rc[1])

    H, W = roi_i.shape
    patch_h = max(32, H // n_patches)
    patch_w = max(32, W // n_patches)

    ys = np.linspace(0, max(0, H - patch_h), n_patches, dtype=int)
    xs = np.linspace(0, max(0, W - patch_w), n_patches, dtype=int)

    shift_y_int = int(round(dy))
    shift_x_int = int(round(dx))

    metrics_list = []

    for py in ys:
        for px in xs:
            a = roi_i[py:py + patch_h, px:px + patch_w]

            qy0 = py + shift_y_int
            qx0 = px + shift_x_int
            qy1 = qy0 + patch_h
            qx1 = qx0 + patch_w

            if qy0 < 0 or qx0 < 0 or qy1 > H or qx1 > W:
                continue

            b = roi_j[qy0:qy1, qx0:qx1]
            if a.shape != b.shape or a.size == 0:
                continue

            metrics_list.append(evaluate_patch_metrics(a, b))

    if len(metrics_list) == 0:
        return {
            "tile_i_idx": i,
            "tile_j_idx": j,
            "tile_i_m": m_index_i,
            "tile_j_m": m_index_j,
            "accepted": False,
            "reason": "no_valid_patches",
            "pair_type": pair_type,
            "overlap_w": overlap_w,
            "overlap_h": overlap_h,
            "x_nom_i": xi,
            "y_nom_i": yi,
            "x_nom_j": xj,
            "y_nom_j": yj,
            "dx_nom_j_minus_i": dx_nom,
            "dy_nom_j_minus_i": dy_nom,
            "dx_est": dx,
            "dy_est": dy,
        }

    rmse = float(np.mean([m["rmse"] for m in metrics_list]))
    ssim_vals = [m["ssim"] for m in metrics_list if np.isfinite(m["ssim"])]
    ssim = float(np.mean(ssim_vals)) if len(ssim_vals) > 0 else np.nan

    accepted = rmse < corr_threshold

    return {
        "tile_i_idx": i,
        "tile_j_idx": j,
        "tile_i_m": m_index_i,
        "tile_j_m": m_index_j,
        "accepted": bool(accepted),
        "reason": "accepted" if accepted else "rmse_above_threshold",
        "pair_type": pair_type,
        "overlap_w": overlap_w,
        "overlap_h": overlap_h,
        "x_nom_i": xi,
        "y_nom_i": yi,
        "x_nom_j": xj,
        "y_nom_j": yj,
        "dx_nom_j_minus_i": dx_nom,
        "dy_nom_j_minus_i": dy_nom,
        "dx_est": dx,
        "dy_est": dy,
        "rmse": rmse,
        "ssim": ssim,
    }


def align_tilestack_positions_parallel(
    tilestack: TileStack,
    corr_threshold: float = 0.5,
    upsample_factor: int = 10,
    n_threads: int = 8,
    n_patches: int = 3,
    relative_threshold: float = 2.0,
    absolute_threshold: float = np.inf,
    anchor_zero: bool = True,
    outlier_sigma: float = 3.0,
    max_outlier_iters: int = 5,
    min_overlap_fraction: float = 0.0,
    exclude_diagonal_pairs: bool = True,
    pair_axis_tolerance_px: float = 5.0,
) -> TileStack:
    data = tilestack.data
    N = data.shape[0]
    offsets = np.vstack([(p.x, p.y) for p in tilestack.positions]).astype(float)
    m_indices = list(tilestack.m_indices)

    if data.ndim == 3:
        shapes = np.array([(img.shape[1], img.shape[0]) for img in data], dtype=int)
    elif data.ndim == 4:
        shapes = np.array([(img.shape[1], img.shape[0]) for img in data], dtype=int)
    else:
        raise ValueError(f"Unsupported tile data ndim: {data.ndim}")

    pairs = find_overlapping_pairs(offsets, shapes, min_overlap_fraction=min_overlap_fraction)
    if not pairs:
        logger.warning("No overlapping pairs found; returning original.")
        return tilestack

    worker_args = []
    for i, j in pairs:
        Ai = data[i]
        Bi = data[j]
        xi, yi = offsets[i]
        xj, yj = offsets[j]
        wi, hi = shapes[i]
        wj, hj = shapes[j]

        worker_args.append((
            i, j,
            m_indices[i], m_indices[j],
            Ai, Bi,
            xi, yi, xj, yj,
            wi, hi, wj, hj,
            upsample_factor, corr_threshold, n_patches, pair_axis_tolerance_px
        ))

    results = []
    with ProcessPoolExecutor(max_workers=n_threads) as ex:
        futures = [ex.submit(_estimate_pair_worker, args) for args in worker_args]
        for fut in as_completed(futures):
            results.append(fut.result())

    pair_df = pd.DataFrame(results)
    if pair_df.empty:
        logger.warning("No pair results returned; returning original.")
        return tilestack

    accepted_df = pair_df[pair_df["accepted"] == True].copy()
    if accepted_df.empty:
        logger.warning("All pairs dropped by corr_threshold; returning original.")
        return tilestack

    if exclude_diagonal_pairs:
        accepted_df = accepted_df[
            accepted_df["pair_type"].isin(["horizontal", "vertical"])
        ].copy()

    if accepted_df.empty:
        logger.warning("No accepted non-diagonal pairs remain; returning original.")
        return tilestack

    x_nom = offsets[:, 0].copy()
    y_nom = offsets[:, 1].copy()
    active = accepted_df.copy()

    def build_residuals(z, df):
        x = z[:N]
        y = z[N:]
        residuals = []

        for _, row in df.iterrows():
            i = int(row["tile_i_idx"])
            j = int(row["tile_j_idx"])

            target_dx = (x_nom[j] - x_nom[i]) + float(row["dx_est"])
            target_dy = (y_nom[j] - y_nom[i]) + float(row["dy_est"])

            residuals.append((x[j] - x[i]) - target_dx)
            residuals.append((y[j] - y[i]) - target_dy)

        residuals.append(x[0] - x_nom[0])
        residuals.append(y[0] - y_nom[0])

        return np.array(residuals, dtype=float)

    z0 = np.concatenate([x_nom.copy(), y_nom.copy()])

    x_sol = x_nom.copy()
    y_sol = y_nom.copy()

    for iteration in range(max_outlier_iters + 1):
        res = least_squares(lambda z: build_residuals(z, active), z0, method="trf")
        z = res.x
        x_sol = z[:N]
        y_sol = z[N:]

        pair_residuals = []
        for idx_row, row in active.iterrows():
            i = int(row["tile_i_idx"])
            j = int(row["tile_j_idx"])

            target_dx = (x_nom[j] - x_nom[i]) + float(row["dx_est"])
            target_dy = (y_nom[j] - y_nom[i]) + float(row["dy_est"])

            rx = (x_sol[j] - x_sol[i]) - target_dx
            ry = (y_sol[j] - y_sol[i]) - target_dy
            rnorm = float(np.sqrt(rx * rx + ry * ry))
            pair_residuals.append((idx_row, rnorm))

        if len(pair_residuals) == 0:
            break

        vals = np.array([r for _, r in pair_residuals], dtype=float)
        med = np.median(vals)
        mad = np.median(np.abs(vals - med))

        if mad <= 0:
            break

        robust_sigma = 1.4826 * mad
        cutoff = med + outlier_sigma * robust_sigma

        worst_idx, worst_val = max(pair_residuals, key=lambda x: x[1])

        if worst_val <= cutoff or iteration == max_outlier_iters:
            break

        active = active.drop(index=worst_idx)
        if len(active) == 0:
            logger.warning("All accepted pair constraints were removed; returning original.")
            return tilestack

        z0 = z.copy()

    mosaic_pos = np.column_stack([x_sol, y_sol])

    if anchor_zero:
        mosaic_pos -= mosaic_pos.min(axis=0)

    final_positions = [TilePosition(x=float(x_), y=float(y_)) for x_, y_ in mosaic_pos]

    return TileStack(
        data=tilestack.data,
        positions=final_positions,
        metadata=TileMetadata(
            czi_fname=tilestack.metadata.czi_fname,
            channel=tilestack.metadata.channel,
            scene=tilestack.metadata.scene,
        ),
        m_indices=tilestack.m_indices,
    )


def tilestack_to_mosaic(tilestack: TileStack, blend: bool = True) -> Mosaic:
    d = tilestack.data.shape
    if len(d) == 3:
        _, tile_h, tile_w = d
        tile_c = 1
    else:
        _, tile_h, tile_w, tile_c = d

    min_x = math.floor(min(p.x for p in tilestack.positions))
    min_y = math.floor(min(p.y for p in tilestack.positions))
    max_x = math.ceil(max(p.x for p in tilestack.positions) + tile_w)
    max_y = math.ceil(max(p.y for p in tilestack.positions) + tile_h)

    offset_x = -min_x if min_x < 0 else 0
    offset_y = -min_y if min_y < 0 else 0

    mosaic_width = max_x + offset_x
    mosaic_height = max_y + offset_y

    if tile_c > 1:
        mosaic = np.zeros((mosaic_height, mosaic_width, tile_c), dtype=np.float32)
        weight = np.zeros((mosaic_height, mosaic_width, tile_c), dtype=np.float32)
    else:
        mosaic = np.zeros((mosaic_height, mosaic_width), dtype=np.float32)
        weight = np.zeros((mosaic_height, mosaic_width), dtype=np.float32)

    if blend:
        dx = np.arange(1, tile_w + 1)
        dx = np.minimum(dx, dx[::-1]).astype(np.float32)
        dx /= dx.max()

        dy = np.arange(1, tile_h + 1)
        dy = np.minimum(dy, dy[::-1]).astype(np.float32)
        dy /= dy.max()

        ramp2d = np.outer(dy, dx)
        if tile_c > 1:
            ramp2d = ramp2d[:, :, None]

    for idx, pos in enumerate(tilestack.positions):
        x0 = int(round(pos.x + offset_x))
        y0 = int(round(pos.y + offset_y))

        tile = (
            tilestack.data[idx, :, :, :].astype(np.float32)
            if tile_c > 1
            else tilestack.data[idx, :, :].astype(np.float32)
        )
        tile = np.squeeze(tile)

        if blend:
            mosaic[y0:y0 + tile_h, x0:x0 + tile_w, ...] += tile * ramp2d
            weight[y0:y0 + tile_h, x0:x0 + tile_w, ...] += ramp2d
        else:
            mosaic[y0:y0 + tile_h, x0:x0 + tile_w, ...] += tile
            weight[y0:y0 + tile_h, x0:x0 + tile_w, ...] += 1

    weight[weight == 0] = 1
    blended_mosaic = mosaic / weight

    return Mosaic(
        data=blended_mosaic,
        positions=tilestack.positions,
        metadata=TileMetadata(
            channel=tilestack.metadata.channel,
            czi_fname=tilestack.metadata.czi_fname,
            scene=tilestack.metadata.scene,
        ),
    )


def positions_to_csv(
    tilestack: Union[TileStack, Mosaic], output_csv_path: Path
) -> Path:
    output_csv_path.mkdir(parents=True, exist_ok=True)

    output_csv_fname = (
        f"{tilestack.metadata.czi_fname}_"
        f"{tilestack.metadata.scene}_"
        f"{tilestack.metadata.channel}_positions.csv"
    )

    csv_output_path = output_csv_path.joinpath(output_csv_fname)

    with open(csv_output_path, "w", newline="") as csv_file:
        csv_file.write("tile_filename,x_nom,y_nom\n")

        if isinstance(tilestack, TileStack):
            for m_index, pos in zip(tilestack.m_indices, tilestack.positions):
                output_tif_fname = f"tile_{m_index:04d}.tif"
                csv_file.write(f"{output_tif_fname},{pos.x},{pos.y}\n")
        else:
            for i, pos in enumerate(tilestack.positions):
                output_tif_fname = (
                    f"{tilestack.metadata.czi_fname}_"
                    f"{tilestack.metadata.scene}_"
                    f"{tilestack.metadata.channel}_{i:04d}.tif"
                )
                csv_file.write(f"{output_tif_fname},{pos.x},{pos.y}\n")

    return csv_output_path


def adjust_image_to_8bit(image_array: npt.NDArray):
    if image_array.dtype == np.uint16:
        image_array = image_array / 65535.0
    elif image_array.dtype == np.uint32:
        image_array = image_array / 4294967295.0
    elif image_array.dtype == np.float32 or image_array.dtype == np.float64:
        max_val = np.max(image_array)
        if max_val <= 0:
            image_array = np.zeros_like(image_array, dtype=np.float32)
        elif max_val < 256:
            image_array = image_array / 255.0
        elif max_val < 65535:
            image_array = image_array / 65535.0
        elif max_val < 4294967295:
            image_array = image_array / 4294967295.0
        else:
            image_array = image_array / max_val
        image_array = np.clip(image_array, 0, 1)
    else:
        return image_array.astype(np.uint8)

    image_array = (image_array * 255).astype(np.uint8)
    return image_array


def prepare_and_save_image(image_array: npt.NDArray, file_path: Union[str, Path]):
    if image_array.ndim == 2:
        is_grayscale = True
    elif image_array.ndim == 3 and image_array.shape[2] == 3:
        is_grayscale = False
    else:
        raise ValueError(
            "Unsupported image format. Image must be either grayscale or RGB."
        )

    image_array = adjust_image_to_8bit(image_array)

    if is_grayscale:
        image = Image.fromarray(image_array, mode="L")
    else:
        bgr_to_rgb_array = image_array[..., ::-1]
        image = Image.fromarray(bgr_to_rgb_array, mode="RGB")

    image.save(str(file_path), format="TIFF")


@singledispatch
def save_mosaic(input_array, output_directory: Path) -> Path:
    raise NotImplementedError(f"Unsupported type: {type(input_array)}")


@save_mosaic.register
def _(input_array: TileStack, output_directory: Path) -> Path:
    mosaic = tilestack_to_mosaic(input_array, blend=BLEND_MOSAIC)
    return save_mosaic(mosaic, output_directory)


@save_mosaic.register
def _(input_array: Mosaic, output_directory: Path) -> Path:
    output_directory.mkdir(parents=True, exist_ok=True)

    output_tif_fname = (
        f"{input_array.metadata.czi_fname}_"
        f"{input_array.metadata.scene}_"
        f"{input_array.metadata.channel}.tif"
    )

    tif_output_path = output_directory.joinpath(output_tif_fname)
    prepare_and_save_image(input_array.data, tif_output_path)

    return tif_output_path


# =============================================================================
# Step 3 utilities: wire masks / boundaries
# =============================================================================
def largest_component(binary_mask: np.ndarray) -> tuple[np.ndarray, int]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    output = np.zeros_like(binary_mask)

    if num_labels <= 1:
        return output, 0

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = 1 + np.argmax(areas)
    largest_area = int(stats[largest_label, cv2.CC_STAT_AREA])

    output[labels == largest_label] = 255
    return output, largest_area


def make_wire_mask(
    image_path: Union[str, Path],
    threshold_value: int,
    min_largest_background_area: int = 0,
    close_iterations: int = 0,
) -> np.ndarray:
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    if img.ndim != 2:
        raise ValueError(f"Expected grayscale image, got shape {img.shape} for {image_path}")

    _, background_candidates = cv2.threshold(
        img, threshold_value, 255, cv2.THRESH_BINARY_INV
    )
    background_candidates = background_candidates.astype(np.uint8)

    if close_iterations > 0:
        kernel = np.ones((3, 3), np.uint8)
        background_candidates = cv2.morphologyEx(
            background_candidates,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=close_iterations,
        )

    largest_background_mask, largest_background_area = largest_component(
        background_candidates
    )

    if largest_background_area < min_largest_background_area:
        return np.full_like(img, 255, dtype=np.uint8)

    wire_mask = np.full_like(img, 255, dtype=np.uint8)
    wire_mask[largest_background_mask > 0] = 0

    return wire_mask


def extract_outer_boundary_from_wire_mask(wire_mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(
        wire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        return np.empty((0, 2), dtype=int)

    largest_contour = max(contours, key=cv2.contourArea)
    boundary = largest_contour[:, 0, :]
    return boundary


def save_boundary_csv(boundary: np.ndarray, csv_path: Path) -> None:
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y"])
        for x, y in boundary:
            writer.writerow([int(x), int(y)])


def save_contour_overlay(
    image_path: Union[str, Path],
    boundary: np.ndarray,
    overlay_path: Path,
) -> None:
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    if img.ndim == 2:
        img_disp = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        img_disp = img_disp.astype(np.uint8)
        img_disp = cv2.cvtColor(img_disp, cv2.COLOR_GRAY2BGR)
    else:
        img_disp = img.copy()

    if len(boundary) > 0:
        contour = boundary.reshape((-1, 1, 2)).astype(np.int32)
        cv2.drawContours(img_disp, [contour], -1, (0, 0, 255), 1)

    cv2.imwrite(str(overlay_path), img_disp)


def load_tile_layout_info(positions_csv: Union[str, Path]) -> dict[int, dict]:
    positions_csv = Path(positions_csv)
    if not positions_csv.is_file():
        raise FileNotFoundError(f"positions CSV not found: {positions_csv}")

    layout: dict[int, dict] = {}

    with open(positions_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {"m_index", "x_nom", "y_nom"}
        if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"CSV must contain columns {required_cols}, found {reader.fieldnames}"
            )

        for row in reader:
            m_index = int(row["m_index"])
            x = float(row["x_nom"])
            y = float(row["y_nom"])
            w = int(float(row["tile_w"])) if "tile_w" in row and row["tile_w"] not in (None, "") else None
            h = int(float(row["tile_h"])) if "tile_h" in row and row["tile_h"] not in (None, "") else None
            layout[m_index] = {"x": x, "y": y, "w": w, "h": h}

    if not layout:
        raise ValueError(f"No tile layout rows found in {positions_csv}")

    widths = [v["w"] for v in layout.values() if v["w"] is not None]
    heights = [v["h"] for v in layout.values() if v["h"] is not None]

    if not widths or not heights:
        raise ValueError(
            "tile_w and tile_h are required in tile_positions_nominal.csv for layout loading."
        )

    default_w = int(round(np.median(widths)))
    default_h = int(round(np.median(heights)))

    for v in layout.values():
        if v["w"] is None:
            v["w"] = default_w
        if v["h"] is None:
            v["h"] = default_h

    return layout


def find_selected_edge_tile_indices_from_layout(
    positions_csv: Union[str, Path],
    include_top: bool = True,
    include_bottom: bool = True,
    include_left: bool = True,
    include_right: bool = True,
    neighbor_tolerance: float = 5.0,
) -> set[int]:
    layout = load_tile_layout_info(positions_csv)
    selected_indices: set[int] = set()

    # Representative spacings from nominal layout
    xs = sorted({round(float(v["x"]), 6) for v in layout.values()})
    ys = sorted({round(float(v["y"]), 6) for v in layout.values()})

    if len(xs) < 2 or len(ys) < 2:
        return set(layout.keys())

    dxs = np.diff(np.array(xs, dtype=float))
    dys = np.diff(np.array(ys, dtype=float))
    col_step = float(np.median(dxs))
    row_step = float(np.median(dys))

    # Group columns (same x) and rows (same y)
    x_groups: list[list[tuple[int, float, float]]] = []
    y_groups: list[list[tuple[int, float, float]]] = []

    def add_to_groups(groups, key_value, tile_entry):
        for members in groups:
            group_key = members[0][1] if groups is x_groups else members[0][2]
            if abs(group_key - key_value) <= neighbor_tolerance:
                members.append(tile_entry)
                return
        groups.append([tile_entry])

    for m_index, tile in layout.items():
        x = float(tile["x"])
        y = float(tile["y"])
        add_to_groups(x_groups, x, (m_index, x, y))
        add_to_groups(y_groups, y, (m_index, x, y))

    # More robust occupancy lookup: quantize relative to observed minimum
    min_x0 = min(float(v["x"]) for v in layout.values())
    min_y0 = min(float(v["y"]) for v in layout.values())

    def qx(x):
        return int(round((x - min_x0) / col_step))

    def qy(y):
        return int(round((y - min_y0) / row_step))

    occupied = {(qx(float(v["x"])), qy(float(v["y"]))) for v in layout.values()}

    def has_tile(x, y):
        return (qx(x), qy(y)) in occupied

    # -------------------------------------------------------------------------
    # LEFT / RIGHT: operate row-by-row
    # -------------------------------------------------------------------------
    for members in y_groups:
        row_members = sorted(members, key=lambda t: t[1])  # sort by x ascending

        # leftmost always included
        if include_left and len(row_members) >= 1:
            leftmost = row_members[0]
            selected_indices.add(leftmost[0])

            # second-from-left candidate: include only if left-facing diagonals are exposed
            if len(row_members) >= 2:
                m_index, x, y = row_members[1]
                top_left_missing = not has_tile(x - col_step, y - row_step)
                bottom_left_missing = not has_tile(x - col_step, y + row_step)

                if top_left_missing or bottom_left_missing:
                    selected_indices.add(m_index)

        # rightmost always included
        if include_right and len(row_members) >= 1:
            rightmost = row_members[-1]
            selected_indices.add(rightmost[0])

            # second-from-right candidate: include only if right-facing diagonals are exposed
            if len(row_members) >= 2:
                m_index, x, y = row_members[-2]
                top_right_missing = not has_tile(x + col_step, y - row_step)
                bottom_right_missing = not has_tile(x + col_step, y + row_step)

                if top_right_missing or bottom_right_missing:
                    selected_indices.add(m_index)

    # -------------------------------------------------------------------------
    # TOP / BOTTOM: operate column-by-column
    # top = min y
    # bottom = max y
    # -------------------------------------------------------------------------
    for members in x_groups:
        col_members = sorted(members, key=lambda t: t[2])  # sort by y ascending

        # topmost always included
        if include_top and len(col_members) >= 1:
            topmost = col_members[0]
            selected_indices.add(topmost[0])

            # second-from-top candidate: include only if top-facing diagonals are exposed
            if len(col_members) >= 2:
                m_index, x, y = col_members[1]
                top_left_missing = not has_tile(x - col_step, y - row_step)
                top_right_missing = not has_tile(x + col_step, y - row_step)

                if top_left_missing or top_right_missing:
                    selected_indices.add(m_index)

        # bottommost always included
        if include_bottom and len(col_members) >= 1:
            bottommost = col_members[-1]
            selected_indices.add(bottommost[0])

            # second-from-bottom candidate: include only if bottom-facing diagonals are exposed
            if len(col_members) >= 2:
                m_index, x, y = col_members[-2]
                bottom_left_missing = not has_tile(x - col_step, y + row_step)
                bottom_right_missing = not has_tile(x + col_step, y + row_step)

                if bottom_left_missing or bottom_right_missing:
                    selected_indices.add(m_index)

    return selected_indices


def batch_masks_and_boundaries(
    input_folder: Union[str, Path],
    output_mask_folder: Union[str, Path],
    output_boundary_folder: Union[str, Path],
    output_overlay_folder: Union[str, Path],
    threshold_value: int,
    extensions=(".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"),
    min_largest_background_area: int = 0,
    close_iterations: int = 0,
    exterior_m_indices: set[int] | None = None,
) -> dict:
    input_folder = Path(input_folder)
    output_mask_folder = Path(output_mask_folder)
    output_boundary_folder = Path(output_boundary_folder)
    output_overlay_folder = Path(output_overlay_folder)

    output_mask_folder.mkdir(parents=True, exist_ok=True)
    output_boundary_folder.mkdir(parents=True, exist_ok=True)
    output_overlay_folder.mkdir(parents=True, exist_ok=True)

    image_paths = []
    for ext in extensions:
        image_paths.extend(input_folder.glob(f"*{ext}"))
        image_paths.extend(input_folder.glob(f"*{ext.upper()}"))

    image_paths = sorted(set(image_paths))

    if not image_paths:
        return {
            "found": 0,
            "succeeded": 0,
            "failed": 0,
            "exterior_processed": 0,
            "interior_full_white": 0,
        }

    succeeded = 0
    failed = 0
    exterior_processed = 0
    interior_full_white = 0

    for image_path in image_paths:
        try:
            stem = image_path.stem
            m_index = None
            if stem.startswith("tile_"):
                try:
                    m_index = int(stem.split("_")[-1])
                except Exception:
                    m_index = None

            img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(f"Could not read image: {image_path}")
            if img.ndim != 2:
                raise ValueError(f"Expected grayscale image, got shape {img.shape} for {image_path}")

            use_normal_masking = True
            if exterior_m_indices is not None and m_index is not None:
                use_normal_masking = m_index in exterior_m_indices

            if use_normal_masking:
                wire_mask = make_wire_mask(
                    image_path=image_path,
                    threshold_value=threshold_value,
                    min_largest_background_area=min_largest_background_area,
                    close_iterations=close_iterations,
                )
                exterior_processed += 1
            else:
                wire_mask = np.full_like(img, 255, dtype=np.uint8)
                interior_full_white += 1

            boundary = extract_outer_boundary_from_wire_mask(wire_mask)

            mask_out = output_mask_folder / f"{image_path.stem}_mask.png"
            csv_out = output_boundary_folder / f"{image_path.stem}_boundary.csv"
            overlay_out = output_overlay_folder / f"{image_path.stem}_overlay.png"

            cv2.imwrite(str(mask_out), wire_mask)
            save_boundary_csv(boundary, csv_out)
            save_contour_overlay(image_path, boundary, overlay_out)

            succeeded += 1
        except Exception:
            failed += 1

    return {
        "found": len(image_paths),
        "succeeded": succeeded,
        "failed": failed,
        "exterior_processed": exterior_processed,
        "interior_full_white": interior_full_white,
    }


# =============================================================================
# Scene processing
# =============================================================================
def process_one_scene(scene_idx_1based: int, czi: CziFile | None = None) -> dict:
    scene_name = f"{SCENE_PREFIX}_{scene_idx_1based}"
    scene_dir = OUT_DIR / scene_name
    tiles_dir = scene_dir / "tiles_nonblank"
    nominal_csv = scene_dir / "tile_positions_nominal.csv"
    stitching_dir = scene_dir / "stitching"

    mask_output_dir = scene_dir / MASK_OUTPUT_FOLDER_NAME
    boundary_output_dir = scene_dir / BOUNDARY_OUTPUT_FOLDER_NAME
    overlay_output_dir = scene_dir / OVERLAY_OUTPUT_FOLDER_NAME

    scene_tic = time.perf_counter()
    step_results: list[StepResult] = []
    step_output_info: dict = {}

    if RUN_EXPORT_FROM_CZI:
        if czi is None:
            raise ValueError("CZI object is required when RUN_EXPORT_FROM_CZI=True")

        filter_cfg = BlankFilterConfig(
            std_thresh=STD_THRESH,
            prange_thresh=PRANGE_THRESH,
            p_low=P_LOW,
            p_high=P_HIGH,
        )

        result, step_result = run_step_with_spinner(
            f"[{scene_name}] Export nonblank tiles + nominal CSV",
            export_scene_tiles_and_nominal_csv,
            czi,
            scene_idx_1based,
            OUT_DIR,
            SCENE_PREFIX,
            filter_cfg,
            SAVE_TILES,
            SAVE_CSV_LAYOUT,
            SAVE_NOMINAL_STITCH,
            suppress_output=True,
        )
        step_results.append(step_result)
        exported_tiles_dir, exported_csv = result
        step_output_info["tiles_dir"] = exported_tiles_dir
        step_output_info["nominal_csv"] = exported_csv

    if RUN_ALIGNMENT_AND_MOSAIC:
        if not tiles_dir.is_dir():
            raise FileNotFoundError(f"tiles_nonblank folder not found: {tiles_dir}")
        if not nominal_csv.is_file():
            raise FileNotFoundError(f"tile_positions_nominal.csv not found: {nominal_csv}")

        def _alignment_pipeline():
            tilestack_obj = tilestack_from_folder_and_csv(
                tile_dir=tiles_dir,
                positions_csv=nominal_csv,
                channel=CHANNEL,
                scene=scene_name,
                czi_fname=SOURCE_NAME,
            )

            aligned_tilestack = align_tilestack_positions_parallel(
                tilestack_obj,
                corr_threshold=CORR_THRESHOLD,
                upsample_factor=UPSAMPLE_FACTOR,
                n_threads=N_THREADS,
                n_patches=N_PATCHES,
                relative_threshold=RELATIVE_THRESHOLD,
                absolute_threshold=ABSOLUTE_THRESHOLD,
                anchor_zero=ANCHOR_ZERO,
                outlier_sigma=OUTLIER_SIGMA,
                max_outlier_iters=MAX_OUTLIER_ITERS,
                min_overlap_fraction=MIN_OVERLAP_FRACTION,
                exclude_diagonal_pairs=EXCLUDE_DIAGONAL_PAIRS,
                pair_axis_tolerance_px=PAIR_AXIS_TOLERANCE_PX,
            )

            csv_path = positions_to_csv(aligned_tilestack, stitching_dir)

            if SAVE_ALIGNED_STITCH:
                mosaic_path = save_mosaic(aligned_tilestack, stitching_dir)
            else:
                mosaic_path = None

            return {
                "aligned_positions_csv": csv_path,
                "mosaic_path": mosaic_path,
                "n_tiles": len(aligned_tilestack.m_indices),
            }

        result, step_result = run_step_with_spinner(
            f"[{scene_name}] Alignment + mosaic",
            _alignment_pipeline,
            suppress_output=True,
        )
        step_results.append(step_result)
        step_output_info.update(result)

    if RUN_MASKS_AND_BOUNDARIES:
        if not tiles_dir.is_dir():
            raise FileNotFoundError(f"tiles_nonblank folder not found: {tiles_dir}")
        if not nominal_csv.is_file():
            raise FileNotFoundError(f"tile_positions_nominal.csv not found: {nominal_csv}")

        exterior_m_indices = find_selected_edge_tile_indices_from_layout(
            nominal_csv,
            include_top=MASK_TOP_EDGE_TILES,
            include_bottom=MASK_BOTTOM_EDGE_TILES,
            include_left=MASK_LEFT_EDGE_TILES,
            include_right=MASK_RIGHT_EDGE_TILES,
            neighbor_tolerance=EXTERIOR_NEIGHBOR_TOLERANCE,
        )
        step_output_info["n_exterior_tiles"] = len(exterior_m_indices)

        result, step_result = run_step_with_spinner(
            f"[{scene_name}] Masks + boundaries",
            batch_masks_and_boundaries,
            tiles_dir,
            mask_output_dir,
            boundary_output_dir,
            overlay_output_dir,
            MASK_THRESHOLD_VALUE,
            MASK_INPUT_EXTENSIONS,
            MASK_MIN_LARGEST_BACKGROUND_AREA,
            MASK_CLOSE_ITERATIONS,
            exterior_m_indices,
            suppress_output=True,
        )
        step_results.append(step_result)
        step_output_info["masking"] = result

    scene_elapsed = time.perf_counter() - scene_tic

    return {
        "scene_name": scene_name,
        "scene_seconds": scene_elapsed,
        "steps": step_results,
        "outputs": step_output_info,
    }


def process_all_scenes_quiet(scene_indices: list[int], czi: CziFile | None = None) -> None:
    for scene_idx in scene_indices:
        process_one_scene_quiet(scene_idx_1based=scene_idx, czi=czi)


def process_one_scene_quiet(scene_idx_1based: int, czi: CziFile | None = None) -> None:
    scene_name = f"{SCENE_PREFIX}_{scene_idx_1based}"
    scene_dir = OUT_DIR / scene_name
    tiles_dir = scene_dir / "tiles_nonblank"
    nominal_csv = scene_dir / "tile_positions_nominal.csv"
    stitching_dir = scene_dir / "stitching"

    mask_output_dir = scene_dir / MASK_OUTPUT_FOLDER_NAME
    boundary_output_dir = scene_dir / BOUNDARY_OUTPUT_FOLDER_NAME
    overlay_output_dir = scene_dir / OVERLAY_OUTPUT_FOLDER_NAME

    if RUN_EXPORT_FROM_CZI:
        if czi is None:
            raise ValueError("CZI object is required when RUN_EXPORT_FROM_CZI=True")

        filter_cfg = BlankFilterConfig(
            std_thresh=STD_THRESH,
            prange_thresh=PRANGE_THRESH,
            p_low=P_LOW,
            p_high=P_HIGH,
        )

        export_scene_tiles_and_nominal_csv(
            czi=czi,
            scene_idx_1based=scene_idx_1based,
            out_dir=OUT_DIR,
            scene_prefix=SCENE_PREFIX,
            filter_cfg=filter_cfg,
            save_tiles=SAVE_TILES,
            save_csv_layout=SAVE_CSV_LAYOUT,
            save_nominal_stitch=SAVE_NOMINAL_STITCH,
        )

    if RUN_ALIGNMENT_AND_MOSAIC:
        if not tiles_dir.is_dir():
            raise FileNotFoundError(f"tiles_nonblank folder not found: {tiles_dir}")
        if not nominal_csv.is_file():
            raise FileNotFoundError(f"tile_positions_nominal.csv not found: {nominal_csv}")

        tilestack_obj = tilestack_from_folder_and_csv(
            tile_dir=tiles_dir,
            positions_csv=nominal_csv,
            channel=CHANNEL,
            scene=scene_name,
            czi_fname=SOURCE_NAME,
        )

        aligned_tilestack = align_tilestack_positions_parallel(
            tilestack_obj,
            corr_threshold=CORR_THRESHOLD,
            upsample_factor=UPSAMPLE_FACTOR,
            n_threads=N_THREADS,
            n_patches=N_PATCHES,
            relative_threshold=RELATIVE_THRESHOLD,
            absolute_threshold=ABSOLUTE_THRESHOLD,
            anchor_zero=ANCHOR_ZERO,
            outlier_sigma=OUTLIER_SIGMA,
            max_outlier_iters=MAX_OUTLIER_ITERS,
            min_overlap_fraction=MIN_OVERLAP_FRACTION,
            exclude_diagonal_pairs=EXCLUDE_DIAGONAL_PAIRS,
            pair_axis_tolerance_px=PAIR_AXIS_TOLERANCE_PX,
        )

        positions_to_csv(aligned_tilestack, stitching_dir)
        if SAVE_ALIGNED_STITCH:
            save_mosaic(aligned_tilestack, stitching_dir)

    if RUN_MASKS_AND_BOUNDARIES:
        if not tiles_dir.is_dir():
            raise FileNotFoundError(f"tiles_nonblank folder not found: {tiles_dir}")
        if not nominal_csv.is_file():
            raise FileNotFoundError(f"tile_positions_nominal.csv not found: {nominal_csv}")

        exterior_m_indices = find_selected_edge_tile_indices_from_layout(
            nominal_csv,
            include_top=MASK_TOP_EDGE_TILES,
            include_bottom=MASK_BOTTOM_EDGE_TILES,
            include_left=MASK_LEFT_EDGE_TILES,
            include_right=MASK_RIGHT_EDGE_TILES,
            neighbor_tolerance=EXTERIOR_NEIGHBOR_TOLERANCE,
        )

        batch_masks_and_boundaries(
            input_folder=tiles_dir,
            output_mask_folder=mask_output_dir,
            output_boundary_folder=boundary_output_dir,
            output_overlay_folder=overlay_output_dir,
            threshold_value=MASK_THRESHOLD_VALUE,
            extensions=MASK_INPUT_EXTENSIONS,
            min_largest_background_area=MASK_MIN_LARGEST_BACKGROUND_AREA,
            close_iterations=MASK_CLOSE_ITERATIONS,
            exterior_m_indices=exterior_m_indices,
        )


# =============================================================================
# Summary printing
# =============================================================================
def print_verbose_summary(scene_summaries: list[dict], total_seconds: float) -> None:
    print("\n" + "=" * 80)
    print("FINAL TIMING SUMMARY")
    print("=" * 80)

    for summary in scene_summaries:
        print(f"\n{summary['scene_name']}")
        print(f"  Scene total: {format_seconds(summary['scene_seconds'])}")

        for step in summary["steps"]:
            status = "OK" if step.success else "FAILED"
            print(f"  - {step.name}: {format_seconds(step.seconds)} [{status}]")

        outputs = summary.get("outputs", {})

        if "n_tiles" in outputs:
            print(f"  Alignment tiles used: {outputs['n_tiles']}")

        if "aligned_positions_csv" in outputs:
            print(f"  Aligned CSV:  {outputs['aligned_positions_csv']}")

        if "mosaic_path" in outputs:
            print(f"  Mosaic:       {outputs['mosaic_path']}")

        if "n_exterior_tiles" in outputs:
            print(f"  Exterior tiles detected: {outputs['n_exterior_tiles']}")

        if "masking" in outputs:
            mk = outputs["masking"]
            print(
                f"  Masking stats: found={mk.get('found', 0)}, "
                f"succeeded={mk.get('succeeded', 0)}, failed={mk.get('failed', 0)}, "
                f"exterior_processed={mk.get('exterior_processed', 0)}, "
                f"interior_full_white={mk.get('interior_full_white', 0)}"
            )

    print("\n" + "-" * 80)
    print(f"Grand total: {format_seconds(total_seconds)}")
    print("-" * 80)

def save_timing_summary_txt(
    scene_summaries: list[dict],
    total_seconds: float,
    out_dir: Path,
    filename: str = "timing_summary.txt",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    lines = []
    lines.append("=" * 80)
    lines.append("FINAL TIMING SUMMARY")
    lines.append("=" * 80)

    for summary in scene_summaries:
        lines.append("")
        lines.append(f"{summary['scene_name']}")
        lines.append(f"  Scene total: {format_seconds(summary['scene_seconds'])}")

        for step in summary["steps"]:
            status = "OK" if step.success else "FAILED"
            lines.append(f"  - {step.name}: {format_seconds(step.seconds)} [{status}]")

        outputs = summary.get("outputs", {})

        if "n_tiles" in outputs:
            lines.append(f"  Alignment tiles used: {outputs['n_tiles']}")

        if "aligned_positions_csv" in outputs:
            lines.append(f"  Aligned CSV:  {outputs['aligned_positions_csv']}")

        if "mosaic_path" in outputs:
            lines.append(f"  Mosaic:       {outputs['mosaic_path']}")

        if "n_exterior_tiles" in outputs:
            lines.append(f"  Exterior tiles detected: {outputs['n_exterior_tiles']}")

        if "masking" in outputs:
            mk = outputs["masking"]
            lines.append(
                f"  Masking stats: found={mk.get('found', 0)}, "
                f"succeeded={mk.get('succeeded', 0)}, failed={mk.get('failed', 0)}, "
                f"exterior_processed={mk.get('exterior_processed', 0)}, "
                f"interior_full_white={mk.get('interior_full_white', 0)}"
            )

    lines.append("")
    lines.append("-" * 80)
    lines.append(f"Grand total: {format_seconds(total_seconds)}")
    lines.append("-" * 80)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return out_path


# =============================================================================
# Main
# =============================================================================
def main():
    overall_tic = time.perf_counter()

    assert_out_dir_safe(OUT_DIR, force=FORCE_OVERWRITE_OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    czi = None

    if RUN_EXPORT_FROM_CZI:
        if not CZI_PATH.is_file():
            raise FileNotFoundError(f"CZI_PATH does not exist: {CZI_PATH}")

        czi = CziFile(str(CZI_PATH))
        dims_list = czi.get_dims_shape()
        if not isinstance(dims_list, (list, tuple)):
            dims_list = [dims_list]
        n_scenes = len(dims_list)

        if SCENES_TO_PROCESS is None:
            scene_indices = list(range(1, n_scenes + 1))
        else:
            scene_indices = list(SCENES_TO_PROCESS)
    else:
        if SCENES_TO_PROCESS is None:
            raise ValueError(
                "If RUN_EXPORT_FROM_CZI=False, please set SCENES_TO_PROCESS explicitly, "
                "e.g. [1] or [1,2,3]."
            )
        scene_indices = list(SCENES_TO_PROCESS)

    if VERBOSE:
        scene_summaries = []
        for scene_idx in scene_indices:
            summary = process_one_scene(scene_idx_1based=scene_idx, czi=czi)
            scene_summaries.append(summary)

        total_seconds = time.perf_counter() - overall_tic
        print_verbose_summary(scene_summaries, total_seconds)

        timing_log_path = save_timing_summary_txt(
            scene_summaries=scene_summaries,
            total_seconds=total_seconds,
            out_dir=OUT_DIR,
        )
        print(f"Timing summary saved to: {timing_log_path}")
    else:
        spinner = Spinner("Working")
        spinner.start()
        try:
            scene_summaries = []
            with suppress_stdout_stderr_and_info_logs():
                for scene_idx in scene_indices:
                    summary = process_one_scene(scene_idx_1based=scene_idx, czi=czi)
                    scene_summaries.append(summary)

            total_seconds = time.perf_counter() - overall_tic
            timing_log_path = save_timing_summary_txt(
                scene_summaries=scene_summaries,
                total_seconds=total_seconds,
                out_dir=OUT_DIR,
            )
            spinner.stop(f"Done in {format_seconds(total_seconds)}")
            print(f"Timing summary saved to: {timing_log_path}")
        except Exception as e:
            total_seconds = time.perf_counter() - overall_tic
            spinner.stop(f"FAILED after {format_seconds(total_seconds)}")
            raise e


if __name__ == "__main__":
    main()