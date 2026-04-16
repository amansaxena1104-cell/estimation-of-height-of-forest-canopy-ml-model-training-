import rasterio
import os
import numpy as np

chm_folder = "../chm_tiles"
image_path = "../images/naip_reprojected.tif"

dataset_images = "../dataset/images"
dataset_labels = "../dataset/labels"

os.makedirs(dataset_images, exist_ok=True)
os.makedirs(dataset_labels, exist_ok=True)

patch_size = 224
stride = 224

count = 0

# load RGB image
with rasterio.open(image_path) as img_src:
    rgb = img_src.read()

# loop through CHM tiles
files = [f for f in os.listdir(chm_folder) if f.endswith(".tif")]

for f in files:

    chm_path = os.path.join(chm_folder, f)

    with rasterio.open(chm_path) as chm_src:
        chm = chm_src.read(1)

        nodata = chm_src.nodata
        if nodata is not None:
            chm[chm == nodata] = 0

    H, W = chm.shape

    for y in range(0, H - patch_size, stride):
        for x in range(0, W - patch_size, stride):

            height_patch = chm[y:y+patch_size, x:x+patch_size]

            if np.mean(height_patch) < 0.1:
                continue

            rgb_patch = rgb[:, y:y+patch_size, x:x+patch_size]

            if rgb_patch.shape[1] != patch_size or rgb_patch.shape[2] != patch_size:
                continue

            np.save(os.path.join(dataset_images, f"{count}.npy"), rgb_patch)
            np.save(os.path.join(dataset_labels, f"{count}.npy"), height_patch)

            count += 1

print("Dataset size:", count)