"""Stage 5: topographic wetness index (TWI) from the metric-CRS DEM/slope.

Ports notebooks/数据处理&特征提取/DEM特征提取：湿度指数.ipynb. Depends on the metric
DEM and slope rasters produced by terrain.py (stage 4).

Requires the ``whitebox`` package (WhiteboxTools) for depression filling and
D8 flow accumulation -- not needed by any other stage.

Fixes a path-mismatch bug: the original notebook computed and warped TWI to
``data/processed/湿度指数.tif``, then immediately read it back from
``data/processed/DEM特征/湿度指数.tif`` (a different, unrelated path) to
nearest-neighbor-fill it -- so the fill step silently no-op'd or operated on
stale data. Here the warp writes directly to the one path
(``paths.TWI_TIF``, matching every other DEM feature) that gets filled.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

from .nn_fill import nn_fill
from .paths import GBA_GRID_HEIGHT, GBA_GRID_WIDTH, GBA_OUTPUT_BOUNDS_4326

METRIC_NODATA = -9999.0


def fill_and_accumulate_flow(dem_metric_path: Path, dem_filled_path: Path, flow_accum_path: Path) -> None:
    from whitebox.whitebox_tools import WhiteboxTools

    wbt = WhiteboxTools()
    wbt.fill_depressions(str(dem_metric_path), str(dem_filled_path))
    wbt.d8_flow_accumulation(str(dem_filled_path), str(flow_accum_path), out_type="cells")


def compute_twi_metric(slope_metric_path: Path, flow_accum_path: Path, twi_metric_path: Path) -> None:
    with rasterio.open(slope_metric_path) as src:
        slope = src.read(1)
        profile = src.profile
        cellsize = src.res[0]
    with rasterio.open(flow_accum_path) as src:
        flow = src.read(1)
        nodata = src.nodata

    slope = np.where(slope == METRIC_NODATA, np.nan, slope)
    flow = np.where(flow == nodata, np.nan, flow)

    slope_rad = np.deg2rad(slope)
    upslope_area = (flow + 1) * cellsize
    tan_beta = np.maximum(np.tan(slope_rad), 0.001)
    twi = np.log(upslope_area / tan_beta)

    with rasterio.open(twi_metric_path, "w", **profile) as dst:
        dst.write(np.nan_to_num(twi, nan=METRIC_NODATA), 1)


def warp_and_fill_twi(twi_metric_path: Path, twi_output_path: Path, landmask: np.ndarray) -> None:
    from osgeo import gdal

    twi_output_path.parent.mkdir(parents=True, exist_ok=True)
    gdal.Warp(
        str(twi_output_path),
        str(twi_metric_path),
        dstSRS="EPSG:4326",
        outputBounds=GBA_OUTPUT_BOUNDS_4326,
        width=GBA_GRID_WIDTH,
        height=GBA_GRID_HEIGHT,
        resampleAlg="bilinear",
        srcNodata=METRIC_NODATA,
        dstNodata=np.nan,
    )
    with rasterio.open(twi_output_path) as src:
        data = nn_fill(src.read(1), landmask)
        profile = src.profile
    with rasterio.open(twi_output_path, "w", **profile) as dst:
        dst.write(data, 1)
