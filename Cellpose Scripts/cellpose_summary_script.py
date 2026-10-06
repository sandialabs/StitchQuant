from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------- USER SETTINGS ----------------
manual_path = Path(r"F:\cell pose testing for imat\Book1.csv")

auto_summary_paths = {
    "AB Middle Top": Path(r"F:\cell pose testing for imat\AB Middle Top\mask_analysis_output_2\per_image_summary.csv"),
    "AB Top Middle": Path(r"F:\cell pose testing for imat\AB Top Middle\mask_analysis_output_2\per_image_summary.csv"),
    "T73 Middle Bottom": Path(r"F:\cell pose testing for imat\T73 Middle Bottom\mask_analysis_output_2\per_image_summary.csv"),
    "T73 Top Top": Path(r"F:\cell pose testing for imat\T73 Top Top\mask_analysis_output_2\per_image_summary.csv"),
}

output_dir = Path(r"F:\cell pose testing for imat\manual_vs_automatic_comparison_2")

# Use None for automatic scaling
eqd_ylim = (6, 20)
area_ylim = (0, 350)
# ------------------------------------------------

output_dir.mkdir(parents=True, exist_ok=True)


# ---------------- Helpers ----------------
def read_manual_file(path):
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    elif path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported manual file type: {path.suffix}")


def extract_tile_number(mask_file):
    match = re.search(r"tile_(\d+)", str(mask_file))
    if match:
        return int(match.group(1))
    return np.nan


def normalize_sample_name(name):
    name = str(name).strip().lower()

    mapping = {
        "ab middle top": "AB Middle Top",
        "ab top middle": "AB Top Middle",
        "t73 middle bottom": "T73 Middle Bottom",
        "t73 top top": "T73 Top Top",
    }

    return mapping.get(name, name)


def parse_percent(value):
    if pd.isna(value):
        return np.nan

    value = str(value).strip().replace("%", "")
    return float(value) / 100.0


# ---------------- Load manual data ----------------
manual_df = read_manual_file(manual_path)
manual_df.columns = manual_df.columns.str.strip()

manual_df["section"] = manual_df["sample"].apply(normalize_sample_name)
manual_df["tile"] = manual_df["tile #"].astype(int)

manual_df["al_matrix_fraction"] = manual_df["Al-matrix proportion"].apply(parse_percent)

manual_df = manual_df.rename(
    columns={
        "average grain area (um^2)": "manual_area_um2",
        "eqd (um)": "manual_eqd_um",
        "mll (um/intercept)": "manual_mll_um",
    }
)

manual_df = manual_df[
    [
        "section",
        "tile",
        "al_matrix_fraction",
        "manual_mll_um",
        "manual_area_um2",
        "manual_eqd_um",
    ]
]


# ---------------- Load automatic summaries ----------------
auto_rows = []

for section, summary_path in auto_summary_paths.items():
    auto_df = pd.read_csv(summary_path)

    auto_df["section"] = section
    auto_df["tile"] = auto_df["mask_file"].apply(extract_tile_number)

    auto_df = auto_df.rename(
        columns={
            "mean_area_um2": "auto_area_um2",
            "mean_eqd_um": "auto_eqd_um",
        }
    )

    auto_df = auto_df[
        [
            "section",
            "tile",
            "mask_file",
            "auto_area_um2",
            "auto_eqd_um",
        ]
    ]

    auto_rows.append(auto_df)

auto_df = pd.concat(auto_rows, ignore_index=True)


# ---------------- Merge manual and automatic ----------------
merged = pd.merge(
    manual_df,
    auto_df,
    on=["section", "tile"],
    how="inner",
)

if merged.empty:
    raise RuntimeError("No matching manual/automatic tiles found. Check tile numbers and section names.")


# ---------------- Apply Al-matrix fraction to automatic results ----------------
merged["auto_area_um2_adjusted"] = (
    merged["auto_area_um2"] * merged["al_matrix_fraction"]
)

merged["auto_eqd_um_adjusted"] = np.sqrt(
    4 * merged["auto_area_um2_adjusted"] / np.pi
)

merged["diff_area_um2"] = merged["auto_area_um2_adjusted"] - merged["manual_area_um2"]
merged["diff_eqd_um"] = merged["auto_eqd_um_adjusted"] - merged["manual_eqd_um"]


# ---------------- Print Al-matrix fractions ----------------
print("\nAl-matrix fractions used:")
for _, row in merged.sort_values(["section", "tile"]).iterrows():
    print(
        f"{row['section']}, tile {int(row['tile'])}: "
        f"{row['al_matrix_fraction'] * 100:.2f}%"
    )


# ---------------- Save merged CSV ----------------
merged.to_csv(output_dir / "manual_vs_automatic_merged.csv", index=False)

print("\nMatched rows:")
print(
    merged[
        [
            "section",
            "tile",
            "al_matrix_fraction",
            "manual_area_um2",
            "auto_area_um2",
            "auto_area_um2_adjusted",
            "manual_eqd_um",
            "auto_eqd_um",
            "auto_eqd_um_adjusted",
        ]
    ]
)


# ---------------- Plot settings ----------------
sections = [
    "AB Middle Top",
    "AB Top Middle",
    "T73 Middle Bottom",
    "T73 Top Top",
]

colors = {
    "AB Middle Top": "tab:blue",
    "AB Top Middle": "tab:orange",
    "T73 Middle Bottom": "tab:green",
    "T73 Top Top": "tab:red",
}


# ---------------- Grouped boxplots ----------------
def make_grouped_boxplot(manual_col, auto_col, ylabel, title, filename, ylim=None):
    fig, ax = plt.subplots(figsize=(11, 6))

    data = []
    positions = []
    base_positions = np.arange(len(sections)) * 3

    for i, section in enumerate(sections):
        subset = merged[merged["section"] == section]

        auto_vals = subset[auto_col].dropna()
        manual_vals = subset[manual_col].dropna()

        data.extend([auto_vals, manual_vals])
        positions.extend([base_positions[i], base_positions[i] + 0.8])

    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=True,
    )

    for j, box in enumerate(bp["boxes"]):
        box.set_facecolor("lightsteelblue" if j % 2 == 0 else "lightgray")
        box.set_edgecolor("black")

    for i, section in enumerate(sections):
        subset = merged[merged["section"] == section]

        ax.scatter(
            np.full(len(subset), base_positions[i]),
            subset[auto_col],
            color="blue",
            edgecolor="black",
            zorder=3,
            label="Automatic adjusted" if i == 0 else None,
        )

        ax.scatter(
            np.full(len(subset), base_positions[i] + 0.8),
            subset[manual_col],
            color="gray",
            edgecolor="black",
            zorder=3,
            label="Manual" if i == 0 else None,
        )

    ax.set_xticks(base_positions + 0.4)
    ax.set_xticklabels(sections, rotation=20, ha="right")

    if ylim is not None:
        ax.set_ylim(ylim)

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300)
    plt.close()


make_grouped_boxplot(
    manual_col="manual_eqd_um",
    auto_col="auto_eqd_um_adjusted",
    ylabel="EQD (µm)",
    title="Manual vs Automatic Adjusted EQD by Section",
    filename="boxplot_manual_vs_auto_adjusted_eqd.png",
    ylim=eqd_ylim,
)

make_grouped_boxplot(
    manual_col="manual_area_um2",
    auto_col="auto_area_um2_adjusted",
    ylabel="Area (µm²)",
    title="Manual vs Automatic Adjusted Area by Section",
    filename="boxplot_manual_vs_auto_adjusted_area.png",
    ylim=area_ylim,
)


# ---------------- Scatter plots ----------------
def make_scatter_plot(manual_col, auto_col, ylabel, title, filename, axis_lim=None):
    fig, ax = plt.subplots(figsize=(7, 7))

    for section in sections:
        subset = merged[merged["section"] == section]

        ax.scatter(
            subset[manual_col],
            subset[auto_col],
            label=section,
            color=colors[section],
            s=70,
            edgecolor="black",
        )

        for _, row in subset.iterrows():
            ax.annotate(
                str(int(row["tile"])),
                (row[manual_col], row[auto_col]),
                fontsize=8,
                xytext=(4, 4),
                textcoords="offset points",
            )

    if axis_lim is not None:
        min_val, max_val = axis_lim
        ax.set_xlim(axis_lim)
        ax.set_ylim(axis_lim)
    else:
        min_val = min(merged[manual_col].min(), merged[auto_col].min())
        max_val = max(merged[manual_col].max(), merged[auto_col].max())

    ax.plot([min_val, max_val], [min_val, max_val], "k--", label="1:1 line")

    ax.set_xlabel(f"Manual {ylabel}")
    ax.set_ylabel(f"Automatic adjusted {ylabel}")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300)
    plt.close()


make_scatter_plot(
    manual_col="manual_eqd_um",
    auto_col="auto_eqd_um_adjusted",
    ylabel="EQD (µm)",
    title="Tile-by-Tile EQD: Manual vs Automatic Adjusted",
    filename="scatter_manual_vs_auto_adjusted_eqd.png",
    axis_lim=eqd_ylim,
)

make_scatter_plot(
    manual_col="manual_area_um2",
    auto_col="auto_area_um2_adjusted",
    ylabel="Area (µm²)",
    title="Tile-by-Tile Area: Manual vs Automatic Adjusted",
    filename="scatter_manual_vs_auto_adjusted_area.png",
    axis_lim=area_ylim,
)


# ---------------- Difference plots ----------------
def make_difference_plot(diff_col, ylabel, title, filename):
    plot_df = merged.copy()
    plot_df["tile_label"] = plot_df["section"] + "\nTile " + plot_df["tile"].astype(str)
    plot_df = plot_df.sort_values(["section", "tile"]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(plot_df))

    for section in sections:
        subset = plot_df[plot_df["section"] == section]
        x_vals = subset.index.values

        ax.scatter(
            x_vals,
            subset[diff_col],
            label=section,
            color=colors[section],
            s=70,
            edgecolor="black",
            zorder=3,
        )

    ax.axhline(0, color="black", linestyle="--", linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["tile_label"], rotation=60, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300)
    plt.close()


make_difference_plot(
    diff_col="diff_eqd_um",
    ylabel="Automatic adjusted - Manual EQD (µm)",
    title="Tile-by-Tile EQD Difference",
    filename="difference_auto_adjusted_minus_manual_eqd.png",
)

make_difference_plot(
    diff_col="diff_area_um2",
    ylabel="Automatic adjusted - Manual Area (µm²)",
    title="Tile-by-Tile Area Difference",
    filename="difference_auto_adjusted_minus_manual_area.png",
)


print(f"\nSaved merged CSV to: {output_dir / 'manual_vs_automatic_merged.csv'}")
print(f"Saved plots to: {output_dir}")