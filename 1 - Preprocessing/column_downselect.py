from pathlib import Path
import shutil
import pandas as pd


# =============================================================================
# User settings
# =============================================================================

positions_csv = Path(
    r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Top_Top\Scene_1\stitching\Zeiss_Upright_Scene_1_Brightfield_positions.csv"
)

image_folder = Path(
    r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Top_Top\Scene_1\tiles_nonblank_corrected"
)

output_folder = Path(
    r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Top_Top\Scene_1\Column Downselect tiles"
)

output_folder.mkdir(parents=True, exist_ok=True)

# Set True first if you want to preview without copying
dry_run = False

# Number of center tile columns to select
center_width = 10

# Approximate x-distance between neighboring tile columns.
# Based on your earlier data, this looked close to 2032 pixels.
estimated_column_pitch = 2032.0

# Selection method:
#   "center_band" = recommended for your rotated/float x_nom data
#   "exact_unique_x" = old behavior, only works if repeated x values are exact
selection_method = "center_band"

# File extensions to try when using m_index or extensionless tile_filename
extensions = [".tif", ".tiff", ".png"]


# =============================================================================
# Helper functions
# =============================================================================

def find_files_from_tile_filename(tile_filename, image_folder):
    """
    Find a tile image using the tile_filename column.

    Handles cases where tile_filename is:
        tile_0047.tif
        tile_0047.png
        E:\\some\\full\\path\\tile_0047.tif

    Returns a list of matching Path objects.
    """
    if pd.isna(tile_filename):
        return []

    tile_filename = str(tile_filename).strip()

    if tile_filename == "":
        return []

    tile_path = Path(tile_filename)

    # Case 1: tile_filename is already a full path
    if tile_path.is_absolute():
        if tile_path.exists():
            return [tile_path]
        return []

    # Case 2: tile_filename is just a filename relative to image_folder
    candidate = image_folder / tile_path.name

    if candidate.exists():
        return [candidate]

    # Case 3: filename has no extension, try common extensions
    if tile_path.suffix == "":
        matched_files = []

        for ext in extensions:
            candidate = image_folder / f"{tile_path.name}{ext}"
            if candidate.exists():
                matched_files.append(candidate)

        return matched_files

    return []


def find_files_from_m_index(m_index, image_folder):
    """
    Find tile image files using m_index.

    Example:
        m_index = 47

    Looks for:
        tile_0047.tif
        tile_0047.tiff
        tile_0047.png
    """
    if pd.isna(m_index):
        return []

    idx = int(m_index)

    matched_files = []

    for ext in extensions:
        matched_files.extend(image_folder.glob(f"tile_{idx:04d}{ext}"))

    matched_files = sorted(set(matched_files))

    return matched_files


def get_tile_identifier(row, has_tile_filename, has_m_index):
    """
    Build a readable identifier for missing-file reporting.
    """
    parts = []

    if has_tile_filename and pd.notna(row.get("tile_filename", None)):
        parts.append(f"tile_filename={row['tile_filename']}")

    if has_m_index and pd.notna(row.get("m_index", None)):
        parts.append(f"m_index={row['m_index']}")

    if parts:
        return ", ".join(parts)

    return "unknown tile"


def choose_x_column(df):
    """
    Choose the x-position column.
    """
    if "x_nom" in df.columns:
        return "x_nom"
    elif "x" in df.columns:
        return "x"
    elif "X" in df.columns:
        return "X"
    else:
        raise ValueError(
            f"Could not find x-position column. Columns are: {list(df.columns)}"
        )


def select_center_band(df, x_col, center_width, estimated_column_pitch):
    """
    Select tiles whose x-position falls inside a center x-band.

    This is better than exact unique x matching when every tile has a slightly
    different floating-point x-position.
    """
    x_values = pd.to_numeric(df[x_col], errors="coerce")

    valid = x_values.notna()

    if not valid.any():
        raise ValueError(f"No valid numeric values found in x column: {x_col}")

    df_valid = df.loc[valid].copy()
    x_values = x_values.loc[valid]

    x_min = float(x_values.min())
    x_max = float(x_values.max())

    # Use midpoint of the full x extent
    center_x = 0.5 * (x_min + x_max)

    # Total width of desired selected band
    band_width = center_width * estimated_column_pitch

    x_low = center_x - 0.5 * band_width
    x_high = center_x + 0.5 * band_width

    selected = df_valid[
        (pd.to_numeric(df_valid[x_col], errors="coerce") >= x_low)
        &
        (pd.to_numeric(df_valid[x_col], errors="coerce") <= x_high)
    ].copy()

    selection_info = {
        "x_min": x_min,
        "x_max": x_max,
        "center_x": center_x,
        "band_width": band_width,
        "x_low": x_low,
        "x_high": x_high,
    }

    return selected, selection_info


def select_exact_unique_x(df, x_col, center_width):
    """
    Original behavior: select center N unique x-values exactly.

    This only works if every tile in the same column has exactly the same x.
    It does not work well for rotated/float positions where nearly every x is unique.
    """
    unique_x = sorted(pd.to_numeric(df[x_col], errors="coerce").dropna().unique())
    n_cols = len(unique_x)

    if center_width > n_cols:
        raise ValueError(
            f"Requested center_width={center_width}, but only detected {n_cols} unique x values."
        )

    start = (n_cols - center_width) // 2
    selected_x = unique_x[start:start + center_width]

    selected = df[df[x_col].isin(selected_x)].copy()

    selection_info = {
        "n_unique_x": n_cols,
        "selected_x": selected_x,
    }

    return selected, selection_info


# =============================================================================
# Load tile positions
# =============================================================================

df = pd.read_csv(positions_csv)

x_col = choose_x_column(df)

# Allow either tile_filename or m_index
has_tile_filename = "tile_filename" in df.columns
has_m_index = "m_index" in df.columns

if not has_tile_filename and not has_m_index:
    raise ValueError(
        "Could not find either 'tile_filename' or 'm_index' column. "
        f"Columns are: {list(df.columns)}"
    )

print(f"Using x-position column: {x_col}")

if has_tile_filename:
    print("Found tile_filename column. Will use tile_filename first.")

if has_m_index:
    print("Found m_index column. Will use m_index as fallback or primary index.")


# =============================================================================
# Select center tile columns
# =============================================================================

if selection_method == "center_band":
    selected, selection_info = select_center_band(
        df=df,
        x_col=x_col,
        center_width=center_width,
        estimated_column_pitch=estimated_column_pitch,
    )

    print()
    print("Selection method: center_band")
    print(f"Full x range: {selection_info['x_min']} to {selection_info['x_max']}")
    print(f"Center x: {selection_info['center_x']}")
    print(f"Estimated column pitch: {estimated_column_pitch}")
    print(f"Selecting center {center_width} columns")
    print(f"Selection band width: {selection_info['band_width']}")
    print(f"Selected x range: {selection_info['x_low']} to {selection_info['x_high']}")
    print(f"Number of selected CSV rows: {len(selected)}")

elif selection_method == "exact_unique_x":
    selected, selection_info = select_exact_unique_x(
        df=df,
        x_col=x_col,
        center_width=center_width,
    )

    print()
    print("Selection method: exact_unique_x")
    print(f"Detected {selection_info['n_unique_x']} exact unique x values.")
    print(f"Selecting center {center_width} exact x values.")
    print("Selected x positions:")
    print(selection_info["selected_x"])
    print(f"Number of selected CSV rows: {len(selected)}")

else:
    raise ValueError(
        f"Unknown selection_method: {selection_method}. "
        "Use 'center_band' or 'exact_unique_x'."
    )

if selected.empty:
    raise ValueError(
        "No tiles were selected. Try increasing estimated_column_pitch "
        "or check that the x-position column is correct."
    )


# =============================================================================
# Copy matching .tif/.tiff/.png files
# =============================================================================

copied = 0
missing = []

# Track copied source files so duplicates are not copied repeatedly
already_copied = set()

for _, row in selected.iterrows():
    matched_files = []

    # First try tile_filename if available
    if has_tile_filename:
        matched_files = find_files_from_tile_filename(
            row["tile_filename"],
            image_folder
        )

    # If tile_filename did not work, fall back to m_index if available
    if not matched_files and has_m_index:
        matched_files = find_files_from_m_index(
            row["m_index"],
            image_folder
        )

    # If nothing found, record as missing
    if not matched_files:
        missing.append(
            get_tile_identifier(
                row=row,
                has_tile_filename=has_tile_filename,
                has_m_index=has_m_index
            )
        )
        continue

    # Copy matched files
    for src in matched_files:
        src = Path(src)

        # Avoid duplicate copies
        src_key = str(src.resolve())

        if src_key in already_copied:
            continue

        already_copied.add(src_key)

        dst = output_folder / src.name

        print(f"{'Would copy' if dry_run else 'Copying'}: {src.name}")

        if not dry_run:
            shutil.copy2(str(src), str(dst))

        copied += 1


# =============================================================================
# Summary
# =============================================================================

print()
print("Done.")
print(f"Selected CSV rows: {len(selected)}")
print(f"Files copied: {copied}")

if missing:
    print()
    print(f"Tiles with no matching file found: {len(missing)}")
    print("First missing entries:")
    for item in missing[:50]:
        print(item)