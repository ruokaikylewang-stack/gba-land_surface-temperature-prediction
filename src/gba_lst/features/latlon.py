"""Stage 6: per-pixel longitude/latitude grids for the LST grid.

Ports notebooks/数据处理&特征提取/经纬度.ipynb.

The original notebook looped over all 334*445 pixels calling ``src.xy(i, j)``
one at a time; this vectorizes the same pixel-center affine transform over
the whole grid at once. It also used
``data/processed/插值后LST/2000_03.tif`` as its reference raster, which (like
lucc_dem.py) doesn't exist yet this early in the pipeline -- any cropped LST
raster has the same transform/CRS/shape, so this takes a reference path
from ``LST_CROPPED_DIR`` instead.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio


def build_lonlat_grids(reference_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    with rasterio.open(reference_path) as src:
        profile = src.profile
        height, width = src.shape
        transform = src.transform

    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    # pixel-center coordinates, matching rasterio's default `src.xy(row, col)`
    lon = transform.c + (cols + 0.5) * transform.a + (rows + 0.5) * transform.b
    lat = transform.f + (cols + 0.5) * transform.d + (rows + 0.5) * transform.e
    return lon, lat, profile


def write_lonlat_grids(reference_path: Path, lon_path: Path, lat_path: Path) -> None:
    lon, lat, profile = build_lonlat_grids(reference_path)
    with rasterio.open(lon_path, "w", **profile) as dst:
        dst.write(lon, 1)
    with rasterio.open(lat_path, "w", **profile) as dst:
        dst.write(lat, 1)
