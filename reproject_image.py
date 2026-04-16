import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

input_image = "../images/m_3711208_ne_12_060_20210915.tif"
output_image = "../images/naip_reprojected.tif"

target_crs = "EPSG:32612"

with rasterio.open(input_image) as src:

    transform, width, height = calculate_default_transform(
        src.crs,
        target_crs,
        src.width,
        src.height,
        *src.bounds,
        resolution=1.0
    )

    kwargs = src.meta.copy()
    kwargs.update({
        "crs": target_crs,
        "transform": transform,
        "width": width,
        "height": height
    })

    with rasterio.open(output_image, "w", **kwargs) as dst:
        for i in range(1, src.count + 1):
            reproject(
                source=rasterio.band(src, i),
                destination=rasterio.band(dst, i),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=target_crs,
                resampling=Resampling.bilinear
            )

print("Reprojected image saved:", output_image)