import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.affinity import translate


TRANSFORM_CSV = Path(
    r"D:/AA7075 RAM2 Polished/SquareDuct_T73/Two Part Top Stitching/combined_2part_tile_positions.csv"
)

EXPORT_FOLDER = Path(
    r"D:/AA7075 RAM2 Polished/SquareDuct_T73/Two Part Top Stitching/Particle Exports Column Downselect"
)

OUT_ALL = EXPORT_FOLDER / "all_sample_boundaries.json"
OUT_INCLUDED = EXPORT_FOLDER / "included_sample_boundaries.json"


# These source_mosaic names must exactly match combined_2part_tile_positions.csv.
SOURCE_PROB_FOLDERS = {
    "A_upper_transformed_to_B": Path(
        r"D:/AA7075 RAM2 Polished/SquareDuct_T73/Top_Top/Scene_1/Prob Maps Column Downselect"
    ),
    "B_bottom_reference": Path(
        r"D:/AA7075 RAM2 Polished/SquareDuct_T73/Top_Bottom/Scene_1/Prob Maps Column Downselect"
    ),
}


# Match your YAML top_combined omit rules.
OMIT_TOP_TILES = [
    {
        "source_mosaic": "A_upper_transformed_to_B",
        "tile_indices": [],
        "tile_index_ranges": [
            [94, 103],
        ],
    },
    {
        "source_mosaic": "B_bottom_reference",
        "tile_indices": [],
        "tile_index_ranges": [
            [1480, 1482],
            [1546, 1555],
        ],
    },
]


# This is likely needed because particle exports from a downselected set are
# usually re-zeroed to the selected mosaic origin.
REBASE_TO_SELECTED_ORIGIN = True


def get_available_prob_tile_filenames(prob_folder):
    """
    Converts:
      tile_0094_prob.tif -> tile_0094.tif
    """

    available = set()

    for p in prob_folder.glob("tile_*_prob.tif"):
        parts = p.stem.split("_")

        if len(parts) >= 2 and parts[0] == "tile":
            tile_index = int(parts[1])
            available.add(f"tile_{tile_index:04d}.tif")

    return available


def expand_omit_rules(rules):
    omitted = set()

    for rule in rules:
        source_mosaic = rule["source_mosaic"]

        indices = set(int(i) for i in rule.get("tile_indices", []) or [])

        for start, stop in rule.get("tile_index_ranges", []) or []:
            indices.update(range(int(start), int(stop) + 1))

        for idx in indices:
            omitted.add((source_mosaic, f"tile_{idx:04d}.tif"))

    return omitted


def build_union_from_rows(df):
    polygons = []

    for _, row in df.iterrows():
        downscale = float(row["downscale"])

        pts_downscaled = np.array(
            [
                [row["corner_tl_x_canvas"], row["corner_tl_y_canvas"]],
                [row["corner_tr_x_canvas"], row["corner_tr_y_canvas"]],
                [row["corner_br_x_canvas"], row["corner_br_y_canvas"]],
                [row["corner_bl_x_canvas"], row["corner_bl_y_canvas"]],
            ],
            dtype=float,
        )

        pts_fullres = pts_downscaled / downscale

        poly = Polygon(pts_fullres)

        if not poly.is_valid:
            poly = poly.buffer(0)

        if not poly.is_empty and poly.area > 0:
            polygons.append(poly)

    if not polygons:
        raise ValueError("No valid tile polygons found.")

    return unary_union(polygons).buffer(0)


def geom_to_boundary_json_dict(geom):
    out = {
        "exteriors": [],
        "interiors": [],
    }

    if isinstance(geom, Polygon):
        polygons = [geom]
    elif isinstance(geom, MultiPolygon):
        polygons = list(geom.geoms)
    else:
        polygons = list(geom.geoms)

    for poly in polygons:
        if poly.is_empty or poly.area <= 0:
            continue

        out["exteriors"].append(np.asarray(poly.exterior.coords, dtype=float).tolist())

        for interior in poly.interiors:
            out["interiors"].append(np.asarray(interior.coords, dtype=float).tolist())

    return out


def main():
    EXPORT_FOLDER.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRANSFORM_CSV)

    available_by_source = {}

    for source_mosaic, prob_folder in SOURCE_PROB_FOLDERS.items():
        available = get_available_prob_tile_filenames(prob_folder)

        if not available:
            raise FileNotFoundError(
                f"No tile_*_prob.tif files found for source '{source_mosaic}' "
                f"in folder: {prob_folder}"
            )

        available_by_source[source_mosaic] = available

    def row_is_available(row):
        source = row["source_mosaic"]
        tile_filename = row["tile_filename"]

        if source not in available_by_source:
            return False

        return tile_filename in available_by_source[source]

    available_mask = df.apply(row_is_available, axis=1)
    df_available = df[available_mask].copy()

    omitted = expand_omit_rules(OMIT_TOP_TILES)

    omit_mask = df_available.apply(
        lambda row: (row["source_mosaic"], row["tile_filename"]) in omitted,
        axis=1,
    )

    all_df = df_available.copy()
    included_df = df_available[~omit_mask].copy()

    print(f"Total transform rows: {len(df)}")
    print(f"Rows matching source prob folders: {len(df_available)}")
    print(f"Omitted rows from matched set: {int(omit_mask.sum())}")
    print(f"Included rows: {len(included_df)}")

    print("\nMatched rows by source:")
    print(df_available["source_mosaic"].value_counts().to_string())

    print("\nOmitted tiles found:")
    if int(omit_mask.sum()) > 0:
        print(
            df_available.loc[
                omit_mask,
                ["source_mosaic", "tile_filename"]
            ].to_string(index=False)
        )
    else:
        print("  None")

    all_geom = build_union_from_rows(all_df)
    included_geom = build_union_from_rows(included_df)

    if REBASE_TO_SELECTED_ORIGIN:
        xmin, ymin, xmax, ymax = all_geom.bounds

        all_geom = translate(all_geom, xoff=-xmin, yoff=-ymin)
        included_geom = translate(included_geom, xoff=-xmin, yoff=-ymin)

        print(f"\nRebased selected boundary origin by x={xmin:.3f}, y={ymin:.3f}")

    all_boundaries = geom_to_boundary_json_dict(all_geom)
    included_boundaries = geom_to_boundary_json_dict(included_geom)

    with open(OUT_ALL, "w", encoding="utf-8") as f:
        json.dump(all_boundaries, f)

    with open(OUT_INCLUDED, "w", encoding="utf-8") as f:
        json.dump(included_boundaries, f)

    print(f"\nSaved: {OUT_ALL}")
    print(f"Saved: {OUT_INCLUDED}")
    print(f"All area px^2: {all_geom.area:.2f}")
    print(f"Included area px^2: {included_geom.area:.2f}")


if __name__ == "__main__":
    main()