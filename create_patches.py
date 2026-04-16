import rasterio
import os
import numpy as np

input_folder = "../chm_tiles"
output_folder = "../patches"

os.makedirs(output_folder, exist_ok=True)

patch_size = 224
stride = 224  # no overlap

files = [f for f in os.listdir(input_folder) if f.endswith(".tif")]

patch_id = 0

for f in files:
    path = os.path.join(input_folder, f)

    with rasterio.open(path) as src:
        chm = src.read(1)

        nodata = src.nodata
        if nodata is not None:
            chm[chm == nodata] = 0

    h, w = chm.shape

    for y in range(0, h - patch_size, stride):
        for x in range(0, w - patch_size, stride):
            patch = chm[y:y+patch_size, x:x+patch_size]

            # skip mostly-empty patches
            if np.mean(patch) < 0.1:
                continue

            save_path = os.path.join(output_folder, f"patch_{patch_id}.npy")
            np.save(save_path, patch)

            patch_id += 1

print("Total patches created:", patch_id)