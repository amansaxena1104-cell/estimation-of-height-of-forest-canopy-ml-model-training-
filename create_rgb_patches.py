import rasterio
import os
import numpy as np

image_path = "../images/naip_reprojected.tif"
output_folder = "../rgb_patches"

os.makedirs(output_folder, exist_ok=True)

patch_size = 224
stride = 224

count = 0

with rasterio.open(image_path) as src:

    img = src.read()  # shape: (bands, height, width)

    bands, H, W = img.shape

    for y in range(0, H - patch_size, stride):
        for x in range(0, W - patch_size, stride):

            patch = img[:, y:y+patch_size, x:x+patch_size]

            # skip mostly empty patches
            if np.mean(patch) < 5:
                continue

            save_path = os.path.join(output_folder, f"rgb_patch_{count}.npy")
            np.save(save_path, patch)

            count += 1

print("RGB patches created:", count)