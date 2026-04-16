import rasterio
import matplotlib.pyplot as plt
import os
import numpy as np

folder = "../chm_tiles"

files = [f for f in os.listdir(folder) if f.endswith(".tif")]

print("Total tiles:", len(files))

global_min = 9999
global_max = -9999

for f in files:
    file_path = os.path.join(folder, f)

    with rasterio.open(file_path) as src:
        chm = src.read(1)

        nodata = src.nodata
        if nodata is not None:
            chm[chm == nodata] = 0

        global_min = min(global_min, np.min(chm))
        global_max = max(global_max, np.max(chm))

print("Dataset Min Height:", global_min)
print("Dataset Max Height:", global_max)


file_path = os.path.join(folder, files[0])

with rasterio.open(file_path) as src:
    chm = src.read(1)

    nodata = src.nodata
    if nodata is not None:
        chm[chm == nodata] = 0

plt.imshow(chm, cmap="viridis")
plt.colorbar(label="Height (m)")
plt.title("Canopy Height Map")
plt.show()