import rasterio
import os

image_path = "../images/m_3711208_ne_12_060_20210915.tif"

# pick one CHM tile
chm_folder = "../chm_tiles"
chm_file = os.listdir(chm_folder)[0]
chm_path = os.path.join(chm_folder, chm_file)

with rasterio.open(image_path) as img:
    print("IMAGE CRS:", img.crs)
    print("IMAGE RESOLUTION:", img.res)
    print("IMAGE SIZE:", img.width, img.height)

print("-----")

with rasterio.open(chm_path) as chm:
    print("CHM CRS:", chm.crs)
    print("CHM RESOLUTION:", chm.res)
    print("CHM SIZE:", chm.width, chm.height)