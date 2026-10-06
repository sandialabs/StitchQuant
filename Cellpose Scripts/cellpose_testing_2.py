from cellpose import models, io
from pathlib import Path
import tifffile as tiff
import numpy as np

# ---------------- USER SETTINGS ----------------
folder_pairs = {
    "AB Middle Top": {
        "input_dir": Path(r"F:\cell pose testing for imat\AB Middle Top\Prob Maps"),
        "output_dir": Path(r"F:\cell pose testing for imat\AB Middle Top\cellpose_masks_2"),
    },
    "AB Top Middle": {
        "input_dir": Path(r"F:\cell pose testing for imat\AB Top Middle\Prob Maps"),
        "output_dir": Path(r"F:\cell pose testing for imat\AB Top Middle\cellpose_masks_2"),
    },
    "T73 Middle Bottom": {
        "input_dir": Path(r"F:\cell pose testing for imat\T73 Middle Bottom\Prob Maps"),
        "output_dir": Path(r"F:\cell pose testing for imat\T73 Middle Bottom\cellpose_masks_2"),
    },
    "T73 Top Top": {
        "input_dir": Path(r"F:\cell pose testing for imat\T73 Top Top\Prob Maps"),
        "output_dir": Path(r"F:\cell pose testing for imat\T73 Top Top\cellpose_masks_2"),
    },
}

diameter_option = 60
use_gpu = True
# ------------------------------------------------

io.logger_setup()

model = models.CellposeModel(gpu=use_gpu, pretrained_model="cpsam_v2")

for section_name, paths in folder_pairs.items():
    input_dir = paths["input_dir"]
    output_dir = paths["output_dir"]

    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(input_dir.glob("*.tif")) + sorted(input_dir.glob("*.tiff"))

    print(f"\n==============================")
    print(f"Processing section: {section_name}")
    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Found {len(image_files)} image files")
    print(f"==============================\n")

    for image_file in image_files:
        print(f"Processing: {image_file.name}")

        # Read only first layer/page of TIFF stack
        img = tiff.imread(str(image_file), key=0)
        print("Using first layer, shape:", img.shape)

        mask, flow, style = model.eval(
            img,
            diameter=diameter_option,
            channel_axis=None
        )

        out_path = output_dir / f"{image_file.stem}_mask.tif"
        tiff.imwrite(out_path, mask.astype(np.uint16))

        print(f"Objects found: {int(mask.max())}")
        print(f"Saved: {out_path}")

print("\nDone.")