"""Stage 1: build the land/ocean mask from the cropped monthly LST rasters.

Ports notebooks/数据处理&特征提取/陆地掩膜.ipynb.

A pixel counts as "land" if it has a valid (non-NaN) LST reading in *any*
month -- LST rasters are NaN over open ocean in every month, so this is a
cheap way to derive a land mask without a separate land/sea shapefile.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio


def build_landmask(lst_cropped_dir: Path) -> np.ndarray:
    files = sorted(lst_cropped_dir.glob("*.tif"))
    if not files:
        raise FileNotFoundError(f"no .tif files found in {lst_cropped_dir}")
    valid_stack = []
    for file in files:
        with rasterio.open(file) as src:
            valid_stack.append(~np.isnan(src.read(1)))
    return np.any(np.stack(valid_stack, axis=0), axis=0)
