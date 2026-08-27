"""Stage 3: reproject + crop the raw land-use and DEM rasters onto the LST grid.

Ports notebooks/数据处理&特征提取/土地利用&DEM裁剪大湾区&插值.ipynb.

The original notebook used ``data/processed/插值后LST/2000_03.tif`` as the
reference grid for reprojection -- but that file is only produced by the
(later, folder-mismatched) LST gap-fill stage, so running the notebooks in
file-name order would fail on a fresh checkout. Any already-cropped LST
raster has the identical transform/CRS/shape, so this uses the first file in
``LST_CROPPED_DIR`` (available immediately after stage 2) instead.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject

from .nn_fill import nn_fill
from .paths import LUCC_CLASS_NAMES

# Raw land-use codes are two-digit sub-classes; this collapses them to the 6
# first-level classes used everywhere downstream (see LUCC_CLASS_NAMES).
_LUCC_SUBCLASSES = {
    1: [11, 12],
    2: [21, 22, 23, 24],
    3: [31, 32, 33],
    4: list(range(41, 47)),
    5: [51, 52, 53],
    6: list(range(61, 67)),
}
LUCC_CODE_MAP = {code: cls for cls, codes in _LUCC_SUBCLASSES.items() for code in codes}


def _reproject_to_reference(src_path: Path, ref_path: Path, landmask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Nearest-neighbor reproject `src_path` onto `ref_path`'s grid, restrict
    to land pixels, and nearest-neighbor-fill any remaining gaps."""
    with rasterio.open(src_path) as src, rasterio.open(ref_path) as ref:
        src_data = src.read(1)
        reprojected = np.full((ref.height, ref.width), np.nan)
        reproject(
            source=src_data,
            destination=reprojected,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=ref.transform,
            dst_crs=ref.crs,
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
        dst_data = np.full((ref.height, ref.width), np.nan)
        dst_data[landmask] = reprojected[landmask]
        dst_data = nn_fill(dst_data, landmask)
        profile = ref.profile
        profile.update(nodata=np.nan)
        return dst_data, profile


def crop_and_classify_lucc(
    raw_lucc_path: Path, ref_path: Path, landmask: np.ndarray, output_path: Path
) -> np.ndarray:
    """Reproject the raw land-use raster onto the LST grid and remap its
    two-digit sub-class codes to the 6 first-level classes (1=耕地 .. 6=未利用)."""
    dst_data, profile = _reproject_to_reference(raw_lucc_path, ref_path, landmask)
    remapped = dst_data.copy()
    for code, cls in LUCC_CODE_MAP.items():
        remapped[dst_data == code] = cls
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(remapped, 1)
    return remapped


def lucc_class_statistics(lucc_data: np.ndarray, landmask: np.ndarray) -> pd.DataFrame:
    n_land = int(landmask.sum())
    rows = []
    for cls in range(1, 7):
        count = int(np.sum(lucc_data == cls))
        rows.append({"土地类型": LUCC_CLASS_NAMES[cls], "像元数量": count, "占比": f"{round(count / n_land * 100, 2)}%"})
    return pd.DataFrame(rows)


def crop_dem(raw_dem_path: Path, ref_path: Path, landmask: np.ndarray, output_path: Path) -> np.ndarray:
    dst_data, profile = _reproject_to_reference(raw_dem_path, ref_path, landmask)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(dst_data, 1)
    return dst_data
