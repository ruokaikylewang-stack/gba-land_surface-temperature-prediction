"""Nearest-neighbor NaN fill, shared by every raster stage that needs it.

The old codebase pasted an identical copy of this function into four
different notebooks (土地利用&DEM裁剪大湾区&插值, DEM特征提取：坡度&坡向&地形起伏度,
DEM特征提取：湿度指数, LST缺失率统计&插值) -- this is the one copy.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt


def nn_fill(data: np.ndarray, landmask: np.ndarray) -> np.ndarray:
    """Fill NaN land pixels with the value of their nearest non-NaN neighbor.

    Ocean pixels (``landmask == False``) are left untouched even if NaN --
    only land pixels are ever considered "missing" data to fill.
    """
    missing = np.isnan(data)
    indices = distance_transform_edt(missing, return_distances=False, return_indices=True)
    nn = data[tuple(indices)]
    filled = data.copy()
    fill_mask = missing & landmask
    filled[fill_mask] = nn[fill_mask]
    return filled
