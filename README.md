### Intro
This is an overview of the StitchQuant codebase and how to use it. This work was done by Austin Olivier at SNL-NM during FY26. This work was funded primarily through Jessica Buckner's DREAM LDRD looking at AM of Aluminum RAM alloys and secondarily through the AEM project looking at COTS alloys. If you have any questions, feel free to reach out to my personal email: austinjolivier@gmail.com.
Last Updated 10-5-2026 by Austin Olivier

### First steps:
Install Python and VScode as described in the included python_notes_snl file
Install Fiji: https://fiji.sc/

### Overview of included scripts:
Preprocessing:
    preprocessing_script.py
        main script that opens a czi file, exports the non-blank tiles (defined by contrast in image), saves nominal tile position csv, aligns tiles using FFT based process, saves a mosaic (optional), creates masks, boundary csvs, and overlay images for outer edge tiles, writes an output file showing times from run
    column_downselect.py
        a tile subset/copy script for keeping only the middle columns of a mosaic
    image_lighting_correction.py
        Estimates a blurred illumination pattern from up to 200 images, Combines those into a median “master” lighting field, Saves the master field and a preview png, Divides each tile by that lighting field, Saves corrected tiles

Stitching:
    various scripts for stitching together various types of mosaics. This uses a SIFT/FLANN based process rather than the FFT based process used in the preprocessing script

Particle Segmentation:
    segmentation_extract_particles_default.py
        This is the default segmentation script for a single mosaic. The user must point it to the correct yaml file (segmentation_analysis_yaml_default.yaml) and give the folder name for the probability maps. The yaml will give a scene root, allow the input of omitted and masked tiles, pixel size, and more options for what phases to segment/analyze
    segmentation_extract_particles_multi_mosaic.py
        This is the segmentation script for multiple mosaics. The correct yaml for this is (segmentation_analysis_yaml_multi_mosaics.yaml) and the folder names must match for all probability maps. The address for the correct fully transformed csv giving locations for all tiles from the mosaics should be included. This can be generated using one of the stitching scripts. Sources from the csv as well as the scene roots for all included mosaics must be included as well. The rest of the options are the same as the default script.

Plotting:
    segmentation_make_plots_stitched_mosaic.py
        Plotting script for a single affine-stitched mosaic created by one of the stitching scripts. Uses stitched_mosaic_plotting.yaml and reads the affine_stitching settings. Allows the generation of spatial plots, heatmaps, histograms, density plots, and summary plots. Plots are configurable using True/False boolean values. Best for a single combined stitched mosaic made from overlapping source mosaics.
        
    segmentation_make_plots_single_or_all_sections.py
        Main/general plotting script for one or more sample sections. Uses Segmentation_plotting.yaml for input settings, including configurable plots like above. Yaml settings allow multiple non-overlapping sections to be plotted in a specified order. If only one section is provided, it can behave like a single mosaic plotting script.

Sample Comparisons:
    Comparisons_plotting.py
        Comparing summary data from various samples/mosaics. Uses the yaml Comparison_plotting.yaml to input settings and file locations. The yaml allows multiple mosaics to be grouped into a single label and also allows labels to further be organized by groups. True/False booleans in the yaml are used to decide what plots to generate.

Cellpose:
    cellpose_testing_2.py
        runs cellpose on images and outputs masked images. Can handle multiple image folders.
    cellpose_analyze_masks.py
        analyzes masks from cellpose_testing_2.py, returning summary excel file, histograms, and boxplots
    cellpose_summary_script.py
        creates summary graphs comparing cellpose method with manual grain size (requires csv from user for manual grain size)

Miscellaneous Scripts:
    boundary_json_creation.py
        Uses an affine csv from one of the stitching scripts and the source probability maps to generate a json file corresponding to the boundary of the large-scale sample.
    folder_comparison.py
        Compares two folders (typically one with raw tiles and one with probability maps), deletes any that are present in folder B but missing in folder A, then lists as an output the indices of any tiles that are present in folder A but missing in folder B. This was used while adding/deleting tiles from the tile sample set so that it was a rectangle.
    rating_overlaps.py
        This code was used to check the quality of overlaps for the affine stitching. I didn't actually use this much, the overlay previews that are outputted with the stitching script were usually sufficient to check overlap quality
    segmentation_common.py
        This script contains many helper functions that are used in the segmentation and plotting scripts. It is important to ensure that the segmentation/plotting scripts are pointing to this file correctly or they will return an error when trying to import the associated helper functions
    simple_stitch_rotate_too.py
        This script will stitch tiles together according to a csv file, without performing any overlap analysis or alignment. Useful for when the alignment has already been performed and this script can just point to the proper positions to avoid having to make the script realign everything. Also allows full rotation of the final mosaic and downscaling of the final image to tweak file size/resolution. This is currently only usable on a single mosaic.
    tile_stitch_with_multiple_locations.py
        This can be used with affine stitching csvs containing multiple overlapping mosaics. Allows the user to do segmented or raw tiles based on the naming conventions of the earlier code.

### Notes
- I typically set a working directory in the yamls on the desktop computer to help with run speed. It allows you to open and save files from a hard drive while doing all the heavy lifting on the actual desktop. If you want to run multiple instances at once, just be sure to adjust the working directory for each run or the susbequent runs will raise an error. These files can get large, and while it will delete whatever currently exists in the folder when starting a run, it is good practice to periodically delete the created folders to avoid bloat.

- I only started trying out cellpose, but I included the scripts that I was using. Cellpose can take advantage of a GPU if you have it, but you need to install pytorch in order to be able to set the GPU to true. You can launch the cellpose GUI using the command "python -m cellpose" to figure out ideal settings, then use the scripts to automate over a folder of images.

### Still To-do with the codebase:
make cellpose_testing_2.py more robust - allow user inputs for diameter, cellpose model, user input for tiff layer. The tiff layer is currently hardcoded at 1.
Add how to install pytorch into python notes file
Consolidate scripting steps into a more streamlined workflow
create GUI for easy use
Add rgb capabilities