# StitchQuant

## Intro

This is an overview of the StitchQuant codebase and how to use it. This work was done by Austin Olivier at SNL-NM during FY26. This work was funded through Jessica Buckner's DREAM LDRD looking at AM of Aluminum RAM alloys

If you have any questions, feel free to reach out to my personal email: austinjolivier@gmail.com.

---

## First Steps

1. Install Python and VS Code as described in the included `python_notes_snl` file.
2. Install Fiji: https://fiji.sc/

---

## Overview of Included Scripts

## Preprocessing

### `preprocessing_script.py`

Main script that opens a .czi file, exports the non-blank tiles defined by contrast in the image, saves a nominal tile position CSV, aligns tiles using an FFT-based process, saves a mosaic if desired, creates masks, boundary CSVs, and overlay images for outer edge tiles, and writes an output file showing run times.

### `column_downselect.py`

A tile subset/copy script for keeping only the middle columns of a mosaic.

### `image_lighting_correction.py`

Estimates a blurred illumination pattern from up to 200 images, combines those into a median “master” lighting field, saves the master field and a preview PNG, divides each tile by that lighting field, and saves corrected tiles.

---

## Stitching

Various scripts for stitching together different types of mosaics. These use a SIFT/FLANN-based process rather than the FFT-based process used in the preprocessing script.

---

## Particle Segmentation

### `segmentation_extract_particles_default.py`

Default segmentation script for a single mosaic. The user must input the folder name for the probability maps.

The YAML gives the scene root and allows input of omitted tiles, masked tiles, pixel size, and other options for what phases to segment/analyze.

### `segmentation_extract_particles_multi_mosaic.py`

Segmentation script for multiple mosaics. The folder names must match for all probability maps.

The path for the fully transformed CSV giving locations for all tiles from the mosaics should be included. This CSV can be generated using one of the stitching scripts. Sources from the CSV, as well as the scene roots for all included mosaics, must also be included. The rest of the options are the same as the default script.

---

## Plotting

### `segmentation_make_plots_stitched_mosaic.py`

Plotting script for a single affine-stitched mosaic created by one of the stitching scripts. Uses stitched_mosaic_plotting.yaml and reads the affine_stitching settings.

Allows the generation of spatial plots, heatmaps, histograms, density plots, and summary plots. Plots are configurable using True/False boolean values.

Best for a single combined stitched mosaic made from overlapping source mosaics.

### `segmentation_make_plots_single_or_all_sections.py`

Main/general plotting script for one or more sample sections. Uses segmentation_plotting.yaml for input settings, including configurable plots like above.

YAML settings allow multiple non-overlapping sections to be plotted in a specified order. If only one section is provided, it can behave like a single mosaic plotting script.

---

## Sample Comparisons

### `Comparisons_plotting.py`

Compares summary data from various samples/mosaics. Uses the YAML file Comparison_plotting.yaml to input settings and file locations.

The YAML allows multiple mosaics to be grouped into a single label and also allows labels to be organized further by groups. True/False booleans in the YAML are used to decide what plots to generate.

---

## Cellpose

### `cellpose_testing_2.py`

Runs Cellpose on images and outputs masked images. Can handle multiple image folders.

### `cellpose_analyze_masks.py`

Analyzes masks from cellpose_testing_2.py, returning a summary Excel file, histograms, and boxplots.

### `cellpose_summary_script.py`

Creates summary graphs comparing the Cellpose method with manual grain size measurements. Requires a CSV from the user for manual grain size.

### `Fiji_macro_for_gs_circle.ijm`

Fiji macro to overlay a circle on a micrograph. User input is available to specify the circle diameter if you edit the macro. You just need to make sure that the image has a proper scale.

---

## Fiji Beanshell Scripts

### `16bit_to8bit.bsh`

Convert a folder of images from 16 bit to 8 bit. Images need to match the type that the Weka segmentation model was trained on for accurate results, so this script was made to automate the conversion process.

### `Beanshell_code_to_apply_Weka_model_16bit.bsh`

This is the code to apply a trained Weka segmentation model to a folder of images. Open the code file in Fiji. When you click run, a pop up will request the folder location for the input images, a folder location for the outputted probability maps, and a file location for the Fiji model to apply.

### `take_out_al_matrix_stack.bsh`

You can edit the script for the specified layer to of interest, and it will convert each image stack to a single image stack. eg a 2048 x 2048 x 6 probability map stack will be converted to a 2048 x 2048 x 1 image containing only the specified layer (Al Matrix).

---

## Miscellaneous Scripts

### `boundary_json_creation.py`

Uses an affine CSV from one of the stitching scripts and the source probability maps to generate a JSON file corresponding to the boundary of the large-scale sample.

### `folder_comparison.py`

Compares two folders, typically one with raw tiles and one with probability maps. Deletes any files that are present in folder B but missing in folder A, then lists as output the indices of any tiles that are present in folder A but missing in folder B.

This was used while adding/deleting tiles from the tile sample set so that it was a rectangle.

### `rating_overlaps.py`

Used to check the quality of overlaps for the affine stitching. I did not actually use this much; the overlay previews output by the stitching script were usually sufficient to check overlap quality.

### `segmentation_common.py`

Contains many helper functions that are used in the segmentation and plotting scripts. It is important to ensure that the segmentation/plotting scripts are pointing to this file correctly, or they will return an error when trying to import the associated helper functions.

### `simple_stitch_rotate_too.py`

Stitches tiles together according to a CSV file, without performing any overlap analysis or alignment.

Useful when the alignment has already been performed and this script can simply point to the proper positions to avoid having to realign everything. Also allows full rotation of the final mosaic and downscaling of the final image to adjust file size/resolution.

This is currently only usable on a single mosaic.

### `tile_stitch_with_multiple_locations.py`

Can be used with affine stitching CSVs containing multiple overlapping mosaics. Allows the user to stitch segmented or raw tiles based on the naming conventions of the earlier code.

---

## Notes

- I typically set a working directory in the YAMLs on the desktop computer to help with run speed. It allows you to open and save files from a hard drive while doing all the heavy lifting on the actual desktop. These files can get large. While the scripts will delete whatever currently exists in the folder when starting a run, it is good practice to periodically delete the created folders to avoid bloat.

- If you want to run multiple instances at once, be sure to adjust the working directory for each run, or subsequent runs will raise an error. 

- I only started trying out Cellpose, but I included the scripts that I was using. Cellpose can take advantage of a GPU if you have one, but you need to install PyTorch in order to for it to work with GPU usage set to True.

- You can launch the Cellpose GUI using the following command to figure out ideal settings:

  ```bash
  python -m cellpose

---

## To-do Wishlist:

- make cellpose_testing_2.py more robust - allow user inputs for diameter, cellpose model, user input for tiff layer. The tiff layer is currently hardcoded at 1.

- Add how to install pytorch into python notes file

- Consolidate scripting steps into a more streamlined workflow

- create GUI for easy use

- Add rgb capabilities
