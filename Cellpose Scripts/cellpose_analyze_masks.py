from pathlib import Path
import numpy as np
import pandas as pd
import tifffile as tiff
import matplotlib.pyplot as plt
from skimage.measure import regionprops_table

# ---------------- USER SETTINGS ----------------
folder_pairs = {
    "AB Middle Top": {
        "mask_dir": Path(r"F:\cell pose testing for imat\AB Middle Top\cellpose_masks_2"),
        "output_dir": Path(r"F:\cell pose testing for imat\AB Middle Top\mask_analysis_output_2"),
    },
    "AB Top Middle": {
        "mask_dir": Path(r"F:\cell pose testing for imat\AB Top Middle\cellpose_masks_2"),
        "output_dir": Path(r"F:\cell pose testing for imat\AB Top Middle\mask_analysis_output_2"),
    },
    "T73 Middle Bottom": {
        "mask_dir": Path(r"F:\cell pose testing for imat\T73 Middle Bottom\cellpose_masks_2"),
        "output_dir": Path(r"F:\cell pose testing for imat\T73 Middle Bottom\mask_analysis_output_2"),
    },
    "T73 Top Top": {
        "mask_dir": Path(r"F:\cell pose testing for imat\T73 Top Top\cellpose_masks_2"),
        "output_dir": Path(r"F:\cell pose testing for imat\T73 Top Top\mask_analysis_output_2"),
    },
}

mask_pattern = "*_mask.tif"
pixel_size_um = 0.261852789894584
bins = 30
# ------------------------------------------------


def make_limits(series, force_min=None, force_max=None):
    data = series.dropna()

    xmin = data.min()
    xmax = data.max()

    if force_min is not None:
        xmin = force_min

    if force_max is not None:
        xmax = min(force_max, xmax)

    if xmin == xmax:
        pad = abs(xmin) * 0.05 if xmin != 0 else 1
        xmin -= pad
        xmax += pad

    return xmin, xmax


def percent_weights(data):
    if len(data) == 0:
        return np.array([])
    return np.ones(len(data)) * 100 / len(data)


def analyze_section(section_name, mask_dir, output_dir):
    print("\n==============================")
    print(f"Analyzing section: {section_name}")
    print(f"Mask folder: {mask_dir}")
    print(f"Output folder: {output_dir}")
    print("==============================\n")

    output_dir.mkdir(parents=True, exist_ok=True)

    hist_dir = output_dir / "histograms"
    hist_dir.mkdir(parents=True, exist_ok=True)

    boxplot_dir = output_dir / "boxplots"
    boxplot_dir.mkdir(parents=True, exist_ok=True)

    all_particles = []
    summary_rows = []

    # ---------------- Measure particles ----------------
    for mask_path in sorted(mask_dir.glob(mask_pattern)):
        print(f"Analyzing {mask_path.name}")

        mask = tiff.imread(mask_path)

        props = regionprops_table(
            mask,
            properties=[
                "label",
                "area",
                "perimeter",
                "equivalent_diameter",
            ],
        )

        df = pd.DataFrame(props)

        if df.empty:
            continue

        df.insert(0, "section", section_name)
        df.insert(1, "mask_file", mask_path.name)

        df["area_um2"] = df["area"] * pixel_size_um**2
        df["eqd_um"] = df["equivalent_diameter"] * pixel_size_um

        df["circularity"] = 4 * np.pi * df["area"] / (df["perimeter"] ** 2)
        df["circularity"] = df["circularity"].replace([np.inf, -np.inf], np.nan)

        all_particles.append(df)

        summary_rows.append({
            "section": section_name,
            "mask_file": mask_path.name,
            "particle_count": len(df),

            "mean_area_um2": df["area_um2"].mean(),
            "std_area_um2": df["area_um2"].std(),

            "mean_eqd_um": df["eqd_um"].mean(),
            "std_eqd_um": df["eqd_um"].std(),

            "mean_circularity": df["circularity"].mean(),
            "std_circularity": df["circularity"].std(),
        })

    if not all_particles:
        print(f"No particles found for section: {section_name}")
        return

    particle_df = pd.concat(all_particles, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)

    # ---------------- Save CSVs ----------------
    particle_df.to_csv(output_dir / "particle_measurements_all.csv", index=False)
    summary_df.to_csv(output_dir / "per_image_summary.csv", index=False)

    # ---------------- Common histogram axes ----------------
    area_xlim = make_limits(particle_df["area_um2"])
    eqd_xlim = make_limits(particle_df["eqd_um"])
    circ_xlim = make_limits(particle_df["circularity"], force_min=0, force_max=1.2)

    area_bins = np.linspace(area_xlim[0], area_xlim[1], bins + 1)
    eqd_bins = np.linspace(eqd_xlim[0], eqd_xlim[1], bins + 1)
    circ_bins = np.linspace(circ_xlim[0], circ_xlim[1], bins + 1)

    max_area_percent = 0
    max_eqd_percent = 0
    max_circ_percent = 0

    for _, df in particle_df.groupby("mask_file"):
        area_data = df["area_um2"].dropna()
        eqd_data = df["eqd_um"].dropna()
        circ_data = df["circularity"].dropna()

        if len(area_data) > 0:
            counts, _ = np.histogram(area_data, bins=area_bins)
            percents = counts * 100 / len(area_data)
            max_area_percent = max(max_area_percent, percents.max())

        if len(eqd_data) > 0:
            counts, _ = np.histogram(eqd_data, bins=eqd_bins)
            percents = counts * 100 / len(eqd_data)
            max_eqd_percent = max(max_eqd_percent, percents.max())

        if len(circ_data) > 0:
            counts, _ = np.histogram(circ_data, bins=circ_bins)
            percents = counts * 100 / len(circ_data)
            max_circ_percent = max(max_circ_percent, percents.max())

    area_ylim = (0, max_area_percent * 1.1)
    eqd_ylim = (0, max_eqd_percent * 1.1)
    circ_ylim = (0, max_circ_percent * 1.1)

    # ---------------- Per-image histograms ----------------
    for mask_file, df in particle_df.groupby("mask_file"):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        area_data = df["area_um2"].dropna()
        eqd_data = df["eqd_um"].dropna()
        circ_data = df["circularity"].dropna()

        axes[0].hist(
            area_data,
            bins=area_bins,
            weights=percent_weights(area_data),
            edgecolor="black",
        )
        axes[0].set_title("Area")
        axes[0].set_xlabel("Area (µm²)")
        axes[0].set_ylabel("Percent (%)")
        axes[0].set_xlim(area_xlim)
        axes[0].set_ylim(area_ylim)

        axes[1].hist(
            eqd_data,
            bins=eqd_bins,
            weights=percent_weights(eqd_data),
            edgecolor="black",
        )
        axes[1].set_title("Equivalent Diameter")
        axes[1].set_xlabel("EQD (µm)")
        axes[1].set_ylabel("Percent (%)")
        axes[1].set_xlim(eqd_xlim)
        axes[1].set_ylim(eqd_ylim)

        axes[2].hist(
            circ_data,
            bins=circ_bins,
            weights=percent_weights(circ_data),
            edgecolor="black",
        )
        axes[2].set_title("Circularity")
        axes[2].set_xlabel("Circularity")
        axes[2].set_ylabel("Percent (%)")
        axes[2].set_xlim(circ_xlim)
        axes[2].set_ylim(circ_ylim)

        fig.suptitle(f"{section_name} - {mask_file}")
        plt.tight_layout()

        safe_name = Path(mask_file).stem
        plot_path = hist_dir / f"{safe_name}_histograms_common_axes_percent.png"
        plt.savefig(plot_path, dpi=300)
        plt.close()

    # ---------------- Box plots with image averages overlaid ----------------
    boxplot_specs = [
        {
            "particle_col": "area_um2",
            "summary_col": "mean_area_um2",
            "ylabel": "Area (µm²)",
            "title": "Area Distribution",
            "filename": "boxplot_area_um2.png",
        },
        {
            "particle_col": "eqd_um",
            "summary_col": "mean_eqd_um",
            "ylabel": "EQD (µm)",
            "title": "Equivalent Diameter Distribution",
            "filename": "boxplot_eqd_um.png",
        },
        {
            "particle_col": "circularity",
            "summary_col": "mean_circularity",
            "ylabel": "Circularity",
            "title": "Circularity Distribution",
            "filename": "boxplot_circularity.png",
        },
    ]

    for spec in boxplot_specs:
        particle_col = spec["particle_col"]
        summary_col = spec["summary_col"]

        data = particle_df[particle_col].dropna()
        image_means = summary_df[summary_col].dropna()
        overall_mean_of_images = image_means.mean()

        fig, ax = plt.subplots(figsize=(5, 6))

        ax.boxplot(
            data,
            positions=[1],
            widths=0.35,
            showfliers=False,
            patch_artist=True,
            boxprops=dict(facecolor="lightgray", color="black"),
            medianprops=dict(color="black"),
        )

        x_jitter = np.linspace(-0.08, 0.08, len(image_means))

        ax.scatter(
            1 + x_jitter,
            image_means,
            color="blue",
            s=60,
            label="Image means",
            zorder=3,
        )

        ax.scatter(
            1,
            overall_mean_of_images,
            color="red",
            marker="*",
            s=180,
            label="Mean of image means",
            zorder=4,
        )

        ax.set_xticks([1])
        ax.set_xticklabels(["All images"])
        ax.set_ylabel(spec["ylabel"])
        ax.set_title(f"{section_name} - {spec['title']}")
        ax.legend(loc="upper left")

        plt.tight_layout()
        plt.savefig(boxplot_dir / spec["filename"], dpi=300)
        plt.close()

    print(f"Saved particle measurements to: {output_dir / 'particle_measurements_all.csv'}")
    print(f"Saved summary to: {output_dir / 'per_image_summary.csv'}")
    print(f"Saved histograms to: {hist_dir}")
    print(f"Saved boxplots to: {boxplot_dir}")


# ---------------- Run all sections ----------------
for section_name, paths in folder_pairs.items():
    analyze_section(
        section_name=section_name,
        mask_dir=paths["mask_dir"],
        output_dir=paths["output_dir"],
    )

print("\nDone analyzing all sections.")