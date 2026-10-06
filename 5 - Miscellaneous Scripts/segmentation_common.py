import os
import csv
import re
import json
import time
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tiff
import yaml

from PIL import Image
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union


DEFAULT_PHASE_COLOR_CYCLE = [
    (255, 140, 0),
    (0, 180, 255),
    (0, 160, 80),
    (220, 50, 50),
    (140, 80, 180),
    (150, 90, 40),
    (220, 105, 180),
    (120, 120, 120),
    (160, 160, 30),
    (0, 180, 180),
]


@dataclass
class AnalysisConfig:
    scene_root: Path
    working_dir: Path

    verbose: bool = True
    omit_tile_indices: set = field(default_factory=set)

    pixel_size_um: float = 1.0

    uncertain_margin_threshold: float = 0.10
    show_uncertain_in_segmented_images: bool = True
    uncertain_display_name: str = "Uncertain"
    uncertain_display_color: tuple = (160, 160, 160)

    class_names: list = field(default_factory=list)
    phases_of_interest: list = field(default_factory=list)

    class_display_names: dict = field(default_factory=dict)
    class_colors_rgb: dict = field(default_factory=dict)

    min_particle_area_px_by_phase: dict = field(default_factory=dict)
    label_below_area_um2_by_phase: dict = field(default_factory=dict)
    label_all_particles_by_phase: dict = field(default_factory=dict)

    edge_weight_floor: float = 0.05
    chunk_rows: int = 1024

    save_per_tile_outputs: bool = True
    save_stitched_outputs: bool = False

    label_dx: int = 50
    label_dy: int = -50

    exclude_border_touching_for_shape_metrics: bool = True
    exclude_border_touching_for_mnn: bool = True
    exclude_border_touching_for_cluster: bool = True

    density_heatmap_bin_size_um: float = 25.0
    cluster_threshold_um: float = 10.0
    mnn_draw_connection_lines: bool = False

    build_height_bin_size_um: float = 25.0
    build_height_bins: int = 40
    build_height_density_ylim_by_phase: dict = field(default_factory=dict)
    build_height_size_ylim_by_phase: dict = field(default_factory=dict)
    build_height_aspect_ratio_ylim_by_phase: dict = field(default_factory=dict)
    topo_levels: int = 12

    make_stitched_labels_tif: bool = False
    make_stitched_labels_png: bool = False
    make_stitched_confidence_tif: bool = False
    make_stitched_confidence_png: bool = False

    make_pie_confidence: bool = True
    make_area_fraction_stacked_bar: bool = True

    make_area_boxplot_combined: bool = False
    make_area_hist_linear_per_phase: bool = False
    make_area_hist_logy_per_phase: bool = False
    make_area_hist_overlay_combined: bool = False

    make_centroid_scatter_per_phase: bool = False

    make_stitched_phase_mask_tif: bool = False
    make_stitched_phase_labeled_tif: bool = False

    make_per_tile_outputs: bool = True
    make_masked_tile_exports: bool = False

    make_number_density_bar: bool = False
    make_density_heatmaps: bool = False
    make_density_topo_plots: bool = False

    make_build_height_hist_per_phase: bool = False
    make_build_height_density_per_phase: bool = False
    make_build_height_area_fraction_per_phase: bool = False

    make_circularity_boxplot_combined: bool = False
    make_circularity_hist_per_phase: bool = False
    make_circularity_hist_overlay: bool = False

    make_aspect_ratio_boxplot_combined: bool = False
    make_aspect_ratio_hist_per_phase: bool = False
    make_aspect_ratio_hist_overlay: bool = False

    make_eqdiam_boxplot_combined: bool = False
    make_eqdiam_hist_linear_per_phase: bool = False
    make_eqdiam_hist_logy_per_phase: bool = False
    make_eqdiam_hist_overlay: bool = False

    make_mnn_same_boxplot_combined: bool = False
    make_mnn_same_boxplot_per_phase: bool = False
    make_mnn_same_hist_per_phase: bool = False
    make_mnn_same_spatial_per_phase: bool = False
    make_mnn_same_hist_overlay: bool = False

    make_mnn_all_boxplot_combined: bool = False
    make_mnn_all_boxplot_per_phase: bool = False
    make_mnn_all_hist_per_phase: bool = False
    make_mnn_all_spatial_per_phase: bool = False
    make_mnn_all_hist_overlay: bool = False

    make_cluster_fraction_bar: bool = False

    make_area_spatial_colormap: bool = False
    make_eqdiam_spatial_colormap: bool = False


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def format_seconds(seconds: float) -> str:
    return f"{seconds:0.2f} s | {seconds / 60:0.2f} min | {seconds / 3600:0.4f} hr"


def setup_logger(name: str, log_path: Path):
    ensure_dir(log_path.parent)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.info(f"Initialized log: {log_path}")
    return logger


def timed_message(logger, message: str):
    print(message)
    if logger is not None:
        logger.info(message)


def load_yaml_config(config_path: Path):
    if not config_path.exists():
        raise FileNotFoundError(f"Config YAML not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if raw is None:
        raise ValueError(f"Config YAML is empty: {config_path}")

    return raw


def normalize_path_field(raw, key):
    if key not in raw:
        raise ValueError(f"Missing required config field: {key}")
    return Path(raw[key])


def get_nested(raw, key, default=None):
    return raw[key] if key in raw else default


def build_config_from_yaml(raw):
    defaults_used = []

    scene_root = normalize_path_field(raw, "scene_root")
    working_dir = normalize_path_field(raw, "working_dir")

    class_names = get_nested(raw, "class_names", None)
    if not class_names:
        raise ValueError("Config must include non-empty 'class_names'.")

    phases_of_interest = get_nested(raw, "phases_of_interest", None)
    if not phases_of_interest:
        raise ValueError("Config must include non-empty 'phases_of_interest'.")

    uncertainty = get_nested(raw, "uncertainty", {}) or {}
    phase_colors = get_nested(raw, "phase_colors", {}) or {}
    phase_display_names = get_nested(raw, "phase_display_names", {}) or {}
    min_particle_area_px_by_phase = get_nested(raw, "min_particle_area_px_by_phase", {}) or {}
    label_settings = get_nested(raw, "label_settings", {}) or {}
    plot_toggles = get_nested(raw, "plot_toggles", {}) or {}
    analysis = get_nested(raw, "analysis", {}) or {}

    class_display_names = {}
    class_colors_rgb = {}
    label_below_area_um2_by_phase = {}
    label_all_particles_by_phase = {}

    for i, phase in enumerate(class_names):
        if phase in phase_display_names:
            class_display_names[phase] = str(phase_display_names[phase])
        else:
            class_display_names[phase] = phase
            defaults_used.append(f"phase_display_names.{phase} missing -> using '{phase}'")

        if phase in phase_colors:
            color = tuple(phase_colors[phase])
            if len(color) != 3:
                raise ValueError(f"phase_colors.{phase} must be RGB length 3")
            class_colors_rgb[phase] = tuple(int(v) for v in color)
        else:
            default_color = DEFAULT_PHASE_COLOR_CYCLE[i % len(DEFAULT_PHASE_COLOR_CYCLE)]
            class_colors_rgb[phase] = default_color
            defaults_used.append(f"phase_colors.{phase} missing -> using default {default_color}")

    for phase in phases_of_interest:
        if phase not in class_names:
            raise ValueError(f"phases_of_interest contains '{phase}', not found in class_names")

        if phase in min_particle_area_px_by_phase:
            min_particle_area_px_by_phase[phase] = int(min_particle_area_px_by_phase[phase])
        else:
            min_particle_area_px_by_phase[phase] = 1
            defaults_used.append(f"min_particle_area_px_by_phase.{phase} missing -> using 1")

        phase_label_cfg = label_settings.get(phase, {})
        mode = str(phase_label_cfg.get("mode", "off")).strip().lower()

        if mode == "all":
            label_all_particles_by_phase[phase] = True
            label_below_area_um2_by_phase[phase] = np.inf
        elif mode == "below_threshold":
            label_all_particles_by_phase[phase] = False
            thresh = phase_label_cfg.get("area_um2_threshold", None)
            if thresh is None:
                label_below_area_um2_by_phase[phase] = np.inf
                defaults_used.append(
                    f"label_settings.{phase}.area_um2_threshold missing for below_threshold -> using inf"
                )
            else:
                label_below_area_um2_by_phase[phase] = float(thresh)
        elif mode == "off":
            label_all_particles_by_phase[phase] = False
            label_below_area_um2_by_phase[phase] = -np.inf
        else:
            raise ValueError(
                f"label_settings.{phase}.mode must be one of: off, all, below_threshold"
            )

        if phase not in label_settings:
            defaults_used.append(f"label_settings.{phase} missing -> using mode 'off'")

    cfg = AnalysisConfig(
        scene_root=scene_root,
        working_dir=working_dir,
        verbose=bool(get_nested(raw, "verbose", True)),
        omit_tile_indices=set(get_nested(raw, "omit_tile_indices", []) or []),
        pixel_size_um=float(get_nested(raw, "pixel_size_um", 1.0)),
        uncertain_margin_threshold=float(uncertainty.get("margin_threshold", 0.10)),
        show_uncertain_in_segmented_images=bool(uncertainty.get("enabled_in_segmented_images", True)),
        uncertain_display_name=str(uncertainty.get("display_name", "Uncertain")),
        uncertain_display_color=tuple(uncertainty.get("color", [160, 160, 160])),
        class_names=list(class_names),
        phases_of_interest=list(phases_of_interest),
        class_display_names=class_display_names,
        class_colors_rgb=class_colors_rgb,
        min_particle_area_px_by_phase=min_particle_area_px_by_phase,
        label_below_area_um2_by_phase=label_below_area_um2_by_phase,
        label_all_particles_by_phase=label_all_particles_by_phase,
        edge_weight_floor=float(analysis.get("edge_weight_floor", 0.05)),
        chunk_rows=int(analysis.get("chunk_rows", 1024)),
        save_per_tile_outputs=bool(analysis.get("save_per_tile_outputs", True)),
        save_stitched_outputs=bool(analysis.get("save_stitched_outputs", False)),
        label_dx=int(analysis.get("label_dx", 50)),
        label_dy=int(analysis.get("label_dy", -50)),
        exclude_border_touching_for_shape_metrics=bool(
            analysis.get("exclude_border_touching_for_shape_metrics", True)
        ),
        exclude_border_touching_for_mnn=bool(
            analysis.get("exclude_border_touching_for_mnn", True)
        ),
        exclude_border_touching_for_cluster=bool(
            analysis.get("exclude_border_touching_for_cluster", True)
        ),
        density_heatmap_bin_size_um=float(analysis.get("density_heatmap_bin_size_um", 25.0)),
        cluster_threshold_um=float(analysis.get("cluster_threshold_um", 10.0)),
        mnn_draw_connection_lines=bool(analysis.get("mnn_draw_connection_lines", False)),
        build_height_bin_size_um=float(analysis.get("build_height_bin_size_um", 25.0)),
        build_height_bins=int(analysis.get("build_height_bins", 40)),
        build_height_density_ylim_by_phase=dict(analysis.get("build_height_density_ylim_by_phase", {}) or {}),
        build_height_size_ylim_by_phase=dict(analysis.get("build_height_size_ylim_by_phase", {}) or {}),
        build_height_aspect_ratio_ylim_by_phase=dict(analysis.get("build_height_aspect_ratio_ylim_by_phase", {}) or {}),
        topo_levels=int(analysis.get("topo_levels", 12)),
        make_stitched_labels_tif=bool(plot_toggles.get("make_stitched_labels_tif", False)),
        make_stitched_labels_png=bool(plot_toggles.get("make_stitched_labels_png", False)),
        make_stitched_confidence_tif=bool(plot_toggles.get("make_stitched_confidence_tif", False)),
        make_stitched_confidence_png=bool(plot_toggles.get("make_stitched_confidence_png", False)),
        make_pie_confidence=bool(plot_toggles.get("make_pie_confidence", True)),
        make_area_fraction_stacked_bar=bool(plot_toggles.get("make_area_fraction_stacked_bar", True)),
        make_area_boxplot_combined=bool(plot_toggles.get("make_area_boxplot_combined", False)),
        make_area_hist_linear_per_phase=bool(plot_toggles.get("make_area_hist_linear_per_phase", False)),
        make_area_hist_logy_per_phase=bool(plot_toggles.get("make_area_hist_logy_per_phase", False)),
        make_area_hist_overlay_combined=bool(plot_toggles.get("make_area_hist_overlay_combined", False)),
        make_centroid_scatter_per_phase=bool(plot_toggles.get("make_centroid_scatter_per_phase", False)),
        make_stitched_phase_mask_tif=bool(plot_toggles.get("make_stitched_phase_mask_tif", False)),
        make_stitched_phase_labeled_tif=bool(plot_toggles.get("make_stitched_phase_labeled_tif", False)),
        make_per_tile_outputs=bool(plot_toggles.get("make_per_tile_outputs", True)),
        make_masked_tile_exports=bool(plot_toggles.get("make_masked_tile_exports", False)),
        make_number_density_bar=bool(plot_toggles.get("make_number_density_bar", False)),
        make_density_heatmaps=bool(plot_toggles.get("make_density_heatmaps", False)),
        make_density_topo_plots=bool(plot_toggles.get("make_density_topo_plots", False)),
        make_build_height_hist_per_phase=bool(plot_toggles.get("make_build_height_hist_per_phase", False)),
        make_build_height_density_per_phase=bool(plot_toggles.get("make_build_height_density_per_phase", False)),
        make_build_height_area_fraction_per_phase=bool(plot_toggles.get("make_build_height_area_fraction_per_phase", False)),
        make_circularity_boxplot_combined=bool(plot_toggles.get("make_circularity_boxplot_combined", False)),
        make_circularity_hist_per_phase=bool(plot_toggles.get("make_circularity_hist_per_phase", False)),
        make_circularity_hist_overlay=bool(plot_toggles.get("make_circularity_hist_overlay", False)),
        make_aspect_ratio_boxplot_combined=bool(plot_toggles.get("make_aspect_ratio_boxplot_combined", False)),
        make_aspect_ratio_hist_per_phase=bool(plot_toggles.get("make_aspect_ratio_hist_per_phase", False)),
        make_aspect_ratio_hist_overlay=bool(plot_toggles.get("make_aspect_ratio_hist_overlay", False)),
        make_eqdiam_boxplot_combined=bool(plot_toggles.get("make_eqdiam_boxplot_combined", False)),
        make_eqdiam_hist_linear_per_phase=bool(plot_toggles.get("make_eqdiam_hist_linear_per_phase", False)),
        make_eqdiam_hist_logy_per_phase=bool(plot_toggles.get("make_eqdiam_hist_logy_per_phase", False)),
        make_eqdiam_hist_overlay=bool(plot_toggles.get("make_eqdiam_hist_overlay", False)),
        make_mnn_same_boxplot_combined=bool(plot_toggles.get("make_mnn_same_boxplot_combined", False)),
        make_mnn_same_boxplot_per_phase=bool(plot_toggles.get("make_mnn_same_boxplot_per_phase", False)),
        make_mnn_same_hist_per_phase=bool(plot_toggles.get("make_mnn_same_hist_per_phase", False)),
        make_mnn_same_spatial_per_phase=bool(plot_toggles.get("make_mnn_same_spatial_per_phase", False)),
        make_mnn_same_hist_overlay=bool(plot_toggles.get("make_mnn_same_hist_overlay", False)),
        make_mnn_all_boxplot_combined=bool(plot_toggles.get("make_mnn_all_boxplot_combined", False)),
        make_mnn_all_boxplot_per_phase=bool(plot_toggles.get("make_mnn_all_boxplot_per_phase", False)),
        make_mnn_all_hist_per_phase=bool(plot_toggles.get("make_mnn_all_hist_per_phase", False)),
        make_mnn_all_spatial_per_phase=bool(plot_toggles.get("make_mnn_all_spatial_per_phase", False)),
        make_mnn_all_hist_overlay=bool(plot_toggles.get("make_mnn_all_hist_overlay", False)),
        make_cluster_fraction_bar=bool(plot_toggles.get("make_cluster_fraction_bar", False)),
        make_area_spatial_colormap=bool(plot_toggles.get("make_area_spatial_colormap", False)),
        make_eqdiam_spatial_colormap=bool(plot_toggles.get("make_eqdiam_spatial_colormap", False)),
    )

    return cfg, defaults_used


def print_defaults_report(defaults_used, logger=None):
    if not defaults_used:
        print("No config defaults were used.")
        if logger is not None:
            logger.info("No config defaults were used.")
        return

    print("Config defaults used:")
    if logger is not None:
        logger.info("Config defaults used:")

    for item in defaults_used:
        print(f"  - {item}")
        if logger is not None:
            logger.info(f"  - {item}")


def save_defaults_report(defaults_used, outpath: Path):
    with open(outpath, "w", encoding="utf-8") as f:
        if not defaults_used:
            f.write("No defaults were used.\n")
        else:
            f.write("Defaults used:\n")
            for item in defaults_used:
                f.write(f"- {item}\n")


def save_user_settings_txt(cfg, defaults_used, outpath):
    settings_lines = [
        f"scene_root = {cfg.scene_root}",
        f"working_dir = {cfg.working_dir}",
        f"verbose = {cfg.verbose}",
        f"omit_tile_indices = {sorted(cfg.omit_tile_indices)}",
        f"pixel_size_um = {cfg.pixel_size_um}",
        f"uncertain_margin_threshold = {cfg.uncertain_margin_threshold}",
        f"show_uncertain_in_segmented_images = {cfg.show_uncertain_in_segmented_images}",
        f"uncertain_display_name = {cfg.uncertain_display_name}",
        f"uncertain_display_color = {cfg.uncertain_display_color}",
        f"class_names = {cfg.class_names}",
        f"phases_of_interest = {cfg.phases_of_interest}",
        f"class_display_names = {cfg.class_display_names}",
        f"class_colors_rgb = {cfg.class_colors_rgb}",
        f"min_particle_area_px_by_phase = {cfg.min_particle_area_px_by_phase}",
        f"label_below_area_um2_by_phase = {cfg.label_below_area_um2_by_phase}",
        f"label_all_particles_by_phase = {cfg.label_all_particles_by_phase}",
        f"edge_weight_floor = {cfg.edge_weight_floor}",
        f"chunk_rows = {cfg.chunk_rows}",
        f"save_per_tile_outputs = {cfg.save_per_tile_outputs}",
        f"save_stitched_outputs = {cfg.save_stitched_outputs}",
        f"label_dx = {cfg.label_dx}",
        f"label_dy = {cfg.label_dy}",
        f"exclude_border_touching_for_shape_metrics = {cfg.exclude_border_touching_for_shape_metrics}",
        f"exclude_border_touching_for_mnn = {cfg.exclude_border_touching_for_mnn}",
        f"exclude_border_touching_for_cluster = {cfg.exclude_border_touching_for_cluster}",
        f"density_heatmap_bin_size_um = {cfg.density_heatmap_bin_size_um}",
        f"cluster_threshold_um = {cfg.cluster_threshold_um}",
        f"mnn_draw_connection_lines = {cfg.mnn_draw_connection_lines}",
        f"build_height_bin_size_um = {cfg.build_height_bin_size_um}",
        f"build_height_bins = {cfg.build_height_bins}",
        f"topo_levels = {cfg.topo_levels}",
        f"make_stitched_labels_tif = {cfg.make_stitched_labels_tif}",
        f"make_stitched_labels_png = {cfg.make_stitched_labels_png}",
        f"make_stitched_confidence_tif = {cfg.make_stitched_confidence_tif}",
        f"make_stitched_confidence_png = {cfg.make_stitched_confidence_png}",
        f"make_pie_confidence = {cfg.make_pie_confidence}",
        f"make_area_fraction_stacked_bar = {cfg.make_area_fraction_stacked_bar}",
        f"make_area_boxplot_combined = {cfg.make_area_boxplot_combined}",
        f"make_area_hist_linear_per_phase = {cfg.make_area_hist_linear_per_phase}",
        f"make_area_hist_logy_per_phase = {cfg.make_area_hist_logy_per_phase}",
        f"make_area_hist_overlay_combined = {cfg.make_area_hist_overlay_combined}",
        f"make_centroid_scatter_per_phase = {cfg.make_centroid_scatter_per_phase}",
        f"make_stitched_phase_mask_tif = {cfg.make_stitched_phase_mask_tif}",
        f"make_stitched_phase_labeled_tif = {cfg.make_stitched_phase_labeled_tif}",
        f"make_per_tile_outputs = {cfg.make_per_tile_outputs}",
        f"make_masked_tile_exports = {cfg.make_masked_tile_exports}",
        f"make_number_density_bar = {cfg.make_number_density_bar}",
        f"make_density_heatmaps = {cfg.make_density_heatmaps}",
        f"make_density_topo_plots = {cfg.make_density_topo_plots}",
        f"make_build_height_hist_per_phase = {cfg.make_build_height_hist_per_phase}",
        f"make_build_height_density_per_phase = {cfg.make_build_height_density_per_phase}",
        f"make_build_height_area_fraction_per_phase = {cfg.make_build_height_area_fraction_per_phase}",
        f"make_circularity_boxplot_combined = {cfg.make_circularity_boxplot_combined}",
        f"make_circularity_hist_per_phase = {cfg.make_circularity_hist_per_phase}",
        f"make_circularity_hist_overlay = {cfg.make_circularity_hist_overlay}",
        f"make_aspect_ratio_boxplot_combined = {cfg.make_aspect_ratio_boxplot_combined}",
        f"make_aspect_ratio_hist_per_phase = {cfg.make_aspect_ratio_hist_per_phase}",
        f"make_aspect_ratio_hist_overlay = {cfg.make_aspect_ratio_hist_overlay}",
        f"make_eqdiam_boxplot_combined = {cfg.make_eqdiam_boxplot_combined}",
        f"make_eqdiam_hist_linear_per_phase = {cfg.make_eqdiam_hist_linear_per_phase}",
        f"make_eqdiam_hist_logy_per_phase = {cfg.make_eqdiam_hist_logy_per_phase}",
        f"make_eqdiam_hist_overlay = {cfg.make_eqdiam_hist_overlay}",
        f"make_mnn_same_boxplot_combined = {cfg.make_mnn_same_boxplot_combined}",
        f"make_mnn_same_boxplot_per_phase = {cfg.make_mnn_same_boxplot_per_phase}",
        f"make_mnn_same_hist_per_phase = {cfg.make_mnn_same_hist_per_phase}",
        f"make_mnn_same_spatial_per_phase = {cfg.make_mnn_same_spatial_per_phase}",
        f"make_mnn_same_hist_overlay = {cfg.make_mnn_same_hist_overlay}",
        f"make_mnn_all_boxplot_combined = {cfg.make_mnn_all_boxplot_combined}",
        f"make_mnn_all_boxplot_per_phase = {cfg.make_mnn_all_boxplot_per_phase}",
        f"make_mnn_all_hist_per_phase = {cfg.make_mnn_all_hist_per_phase}",
        f"make_mnn_all_spatial_per_phase = {cfg.make_mnn_all_spatial_per_phase}",
        f"make_mnn_all_hist_overlay = {cfg.make_mnn_all_hist_overlay}",
        f"make_cluster_fraction_bar = {cfg.make_cluster_fraction_bar}",
        f"make_area_spatial_colormap = {cfg.make_area_spatial_colormap}",
        f"make_eqdiam_spatial_colormap = {cfg.make_eqdiam_spatial_colormap}",
        "",
        "Defaults used:",
    ]
    settings_lines.extend([f"- {x}" for x in defaults_used] if defaults_used else ["- None"])

    with open(outpath, "w", encoding="utf-8") as f:
        f.write("\n".join(settings_lines))


def get_effective_phases_of_interest(cfg: AnalysisConfig):
    class_set = set(cfg.class_names)
    phases = []

    for phase in cfg.phases_of_interest:
        if phase not in class_set:
            raise ValueError(
                f"Requested phase '{phase}' is not present in class_names={cfg.class_names}"
            )
        phases.append(phase)

    if not phases:
        raise ValueError("No valid phases_of_interest remain after applying settings.")

    return phases


def get_phase_color_map(cfg: AnalysisConfig, phases):
    return {phase: cfg.class_colors_rgb[phase] for phase in phases}


def get_display_name(cfg: AnalysisConfig, name):
    return cfg.class_display_names.get(name, name)


def extract_numeric_tile_index(path_obj):
    m = re.fullmatch(r"tile_(\d+)(?:_[A-Za-z0-9\-]+)?", path_obj.stem)
    if not m:
        raise ValueError(
            f"Filename does not match expected tile pattern 'tile_####' or 'tile_####_suffix': {path_obj.name}"
        )
    return int(m.group(1))


def find_tile_files_by_index(folder, suffix_pattern):
    files = list(folder.glob(suffix_pattern))
    out = {}
    for f in files:
        idx = extract_numeric_tile_index(f)
        if idx in out:
            raise RuntimeError(f"Duplicate tile index {idx} in {folder}: {out[idx].name}, {f.name}")
        out[idx] = f
    return out


def find_single_positions_csv(stitching_folder: Path) -> Path:
    csv_candidates = sorted(stitching_folder.glob("*_positions.csv"))

    if len(csv_candidates) == 0:
        raise FileNotFoundError(
            f"No *_positions.csv file found in stitching folder: {stitching_folder}"
        )

    if len(csv_candidates) > 1:
        raise RuntimeError(
            f"Expected exactly one *_positions.csv in {stitching_folder}, "
            f"but found {len(csv_candidates)}:\n" +
            "\n".join(str(p) for p in csv_candidates)
        )

    return csv_candidates[0]


def load_positions(csv_path):
    positions = {}

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        required = {"tile_filename", "x_nom", "y_nom"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

        for row in reader:
            raw_name = os.path.basename(row["tile_filename"]).strip()

            try:
                idx = extract_numeric_tile_index(Path(raw_name))
            except ValueError:
                raise ValueError(
                    f"Could not parse tile index from tile_filename: {row['tile_filename']}"
                )

            x = float(row["x_nom"])
            y = float(row["y_nom"])
            if idx in positions:
                raise RuntimeError(f"Duplicate tile index {idx} in positions CSV")
            positions[idx] = (x, y)

    if not positions:
        raise ValueError("No tile positions found in CSV.")

    return positions


def load_probability_stack(path, n_classes):
    arr = tiff.imread(path)

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D probability stack, got shape {arr.shape} for {path.name}")

    if arr.shape[0] == n_classes:
        out = arr.astype(np.float32)
    elif arr.shape[-1] == n_classes:
        out = np.moveaxis(arr, -1, 0).astype(np.float32)
    else:
        raise ValueError(
            f"Could not identify class axis in shape {arr.shape} for {path.name}; "
            f"expected one axis to equal len(class_names)={n_classes}"
        )

    return out


def load_mask(path):
    suffix = path.suffix.lower()
    if suffix in [".tif", ".tiff"]:
        arr = tiff.imread(path)
    else:
        with Image.open(path) as img:
            arr = np.array(img)

    if arr.ndim == 3:
        arr = arr[..., 0]

    return arr > 0


def load_raw_image(path):
    suffix = path.suffix.lower()
    if suffix in [".tif", ".tiff"]:
        arr = tiff.imread(path)
    else:
        with Image.open(path) as img:
            arr = np.array(img)

    if arr.ndim == 3:
        arr = arr[..., 0]

    return arr


def contrast_adjust_grayscale(img, low_pct=1, high_pct=99):
    img = np.asarray(img)

    if img.size == 0:
        return np.zeros_like(img, dtype=np.uint8)

    lo = np.percentile(img, low_pct)
    hi = np.percentile(img, high_pct)

    if hi <= lo:
        return np.zeros_like(img, dtype=np.uint8)

    img = np.clip(img, lo, hi)
    img = (img - lo) / (hi - lo)
    img = (img * 255.0).astype(np.uint8)
    return img


def load_boundary_csv(path):
    df = pd.read_csv(path)

    required = {"x", "y"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Boundary CSV {path.name} is missing required columns: {missing}")

    out = df[["x", "y"]].copy()
    out["x"] = pd.to_numeric(out["x"], errors="coerce")
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    out = out.dropna(subset=["x", "y"])

    return out


def build_outer_stitched_boundary(boundary_files, tiles_for_boundary, min_x, min_y):
    polygons = []

    for tile in tiles_for_boundary:
        idx = tile["index"]
        bpath = boundary_files.get(idx, None)
        if bpath is None:
            raise RuntimeError(f"Missing boundary CSV for selected tile index {idx}")

        bdf = load_boundary_csv(bpath)
        if len(bdf) < 3:
            continue

        x_offset = int(round(tile["x"])) - min_x
        y_offset = int(round(tile["y"])) - min_y

        xy = bdf[["x", "y"]].to_numpy(dtype=np.float64).copy()
        xy[:, 0] += x_offset
        xy[:, 1] += y_offset

        if not np.allclose(xy[0], xy[-1]):
            xy = np.vstack([xy, xy[0]])

        poly = Polygon(xy)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty and poly.area > 0:
            polygons.append(poly)

    if not polygons:
        return {"exteriors": [], "interiors": []}

    union_geom = unary_union(polygons)

    exteriors = []
    interiors = []

    if isinstance(union_geom, Polygon):
        exteriors.append(np.array(union_geom.exterior.coords))
        for ring in union_geom.interiors:
            interiors.append(np.array(ring.coords))
    elif isinstance(union_geom, MultiPolygon):
        for poly in union_geom.geoms:
            exteriors.append(np.array(poly.exterior.coords))
            for ring in poly.interiors:
                interiors.append(np.array(ring.coords))

    return {"exteriors": exteriors, "interiors": interiors}


def save_boundaries_json(boundary_dict, outpath: Path):
    payload = {
        "exteriors": [np.asarray(x).tolist() for x in boundary_dict.get("exteriors", [])],
        "interiors": [np.asarray(x).tolist() for x in boundary_dict.get("interiors", [])],
    }
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def load_boundaries_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    return {
        "exteriors": [np.asarray(x, dtype=float) for x in raw.get("exteriors", [])],
        "interiors": [np.asarray(x, dtype=float) for x in raw.get("interiors", [])],
    }


def center_weight_map(h, w, floor=0.05):
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    xv, yv = np.meshgrid(xx, yy)

    dist = np.maximum(np.abs(xv), np.abs(yv))
    weights = 1.0 - dist
    weights = np.clip(weights, 0.0, 1.0)
    weights = weights ** 2
    weights = floor + (1.0 - floor) * weights

    return weights.astype(np.float32)


def compute_canvas_from_tiles(tile_records, cfg, selected_indices=None):
    if selected_indices is not None:
        selected_indices = set(selected_indices)
        tile_records = [
            t for t in tile_records
            if t["index"] in selected_indices
        ]

    if not tile_records:
        raise ValueError("No tile records provided after filtering.")

    sample_prob = load_probability_stack(tile_records[0]["prob_path"], len(cfg.class_names))
    _, tile_h, tile_w = sample_prob.shape

    xs = [int(round(t["x"])) for t in tile_records]
    ys = [int(round(t["y"])) for t in tile_records]

    min_x = min(xs)
    min_y = min(ys)
    max_x = max(xs) + tile_w
    max_y = max(ys) + tile_h

    return min_x, min_y, max_x, max_y, tile_h, tile_w


def compute_confidence_margin_from_probs(prob_chunk):
    sorted_probs = np.sort(prob_chunk, axis=0)
    conf_max = sorted_probs[-1]
    conf_second = sorted_probs[-2]
    conf_margin = conf_max - conf_second
    labels_img = np.argmax(prob_chunk, axis=0).astype(np.uint8)
    return labels_img, conf_max.astype(np.float32), conf_margin.astype(np.float32)


def touches_global_border(region_bbox, global_shape):
    minr, minc, maxr, maxc = region_bbox
    H, W = global_shape
    return (minr == 0) or (minc == 0) or (maxr == H) or (maxc == W)


def colorize_labels(label_img, cfg):
    h, w = label_img.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    for i, class_name in enumerate(cfg.class_names):
        rgb[label_img == i] = np.array(cfg.class_colors_rgb[class_name], dtype=np.uint8)

    return rgb


def get_segmented_display_color_map(cfg: AnalysisConfig):
    color_map = {}
    for i, class_name in enumerate(cfg.class_names):
        color_map[i] = cfg.class_colors_rgb[class_name]

    if cfg.show_uncertain_in_segmented_images:
        color_map[len(cfg.class_names)] = cfg.uncertain_display_color

    return color_map


def colorize_labels_with_background(label_img, mask, cfg, label_color_map=None, background_color=(0, 255, 0)):
    if label_color_map is None:
        label_color_map = get_segmented_display_color_map(cfg)

    display_labels = label_img.copy().astype(np.uint8)
    rgb = np.zeros((display_labels.shape[0], display_labels.shape[1], 3), dtype=np.uint8)

    for lbl, color in label_color_map.items():
        rgb[display_labels == lbl] = np.array(color, dtype=np.uint8)

    rgb[~mask] = np.array(background_color, dtype=np.uint8)
    return rgb


def build_display_labels_with_uncertainty(labels_img, conf_margin_img, sample_mask, threshold, uncertain_label_index):
    display_labels = labels_img.copy().astype(np.uint8)
    uncertain_mask = (conf_margin_img < threshold) & sample_mask.astype(bool)
    display_labels[uncertain_mask] = uncertain_label_index
    return display_labels, uncertain_label_index