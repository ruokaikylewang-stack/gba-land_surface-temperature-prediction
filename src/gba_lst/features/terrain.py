"""Stage 4: slope, aspect and terrain relief from the cropped DEM.

Ports notebooks/数据处理&特征提取/DEM特征提取：坡度&坡向&地形起伏度.ipynb.

Slope/aspect/relief all need metric (not degree) pixel distances, so the DEM
is first warped to UTM 49N (``METRIC_CRS``) at 1km resolution, processed
there, then warped back to the EPSG:4326 334x445 grid every other feature
uses. Requires GDAL (``osgeo.gdal``) as a hard dependency, unlike the rest of
this package which only needs rasterio/scipy.

Fixes two bugs from the original notebook: it called ``nn_fill`` in the cell
that warps slope/aspect back to EPSG:4326, one cell *before* the cell that
defined it (only worked because Jupyter kept stale state from a previous
out-of-order run); and it nearest-neighbor-filled slope and aspect but never
relief, for no apparent reason -- all three come from the same warp and can
have the same edge-effect gaps, so relief is now filled consistently too.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import maximum_filter, minimum_filter

from .nn_fill import nn_fill
from .paths import GBA_GRID_HEIGHT, GBA_GRID_WIDTH, GBA_OUTPUT_BOUNDS_4326, METRIC_CRS

METRIC_NODATA = -9999.0


def warp_dem_to_metric(dem_cropped_path: Path, dem_metric_path: Path) -> None:
    from osgeo import gdal

    gdal.Warp(
        str(dem_metric_path),
        str(dem_cropped_path),
        srcSRS="EPSG:4326",
        dstSRS=METRIC_CRS,
        xRes=1000,
        yRes=1000,
        resampleAlg="bilinear",
        srcNodata=np.nan,
        dstNodata=METRIC_NODATA,
    )


def compute_slope_aspect(dem_metric_path: Path, slope_metric_path: Path, aspect_metric_path: Path) -> None:
    from osgeo import gdal

    gdal.DEMProcessing(
        str(slope_metric_path), str(dem_metric_path), "slope", slopeFormat="degree", alg="Horn", computeEdges=True
    )
    gdal.DEMProcessing(
        str(aspect_metric_path), str(dem_metric_path), "aspect", alg="Horn", computeEdges=True, zeroForFlat=False
    )


def compute_relief(dem_metric_path: Path, relief_metric_path: Path) -> None:
    """Terrain relief = max - min elevation in a 3x3 window."""
    with rasterio.open(dem_metric_path) as src:
        data = src.read(1)
        profile = src.profile
        relief = maximum_filter(np.where(data == METRIC_NODATA, -np.inf, data), size=3) - minimum_filter(
            np.where(data == METRIC_NODATA, np.inf, data), size=3
        )
        relief[~np.isfinite(relief)] = np.nan
    profile.update(nodata=np.nan)
    with rasterio.open(relief_metric_path, "w", **profile) as dst:
        dst.write(relief, 1)


def _warp_metric_to_gba_grid(metric_path: Path, output_path: Path) -> None:
    from osgeo import gdal

    gdal.Warp(
        str(output_path),
        str(metric_path),
        dstSRS="EPSG:4326",
        outputBounds=GBA_OUTPUT_BOUNDS_4326,
        width=GBA_GRID_WIDTH,
        height=GBA_GRID_HEIGHT,
        resampleAlg="bilinear",
        dstNodata=np.nan,
    )


def warp_terrain_features_to_gba_grid(
    slope_metric_path: Path,
    aspect_metric_path: Path,
    relief_metric_path: Path,
    slope_out: Path,
    aspect_out: Path,
    relief_out: Path,
    landmask: np.ndarray,
) -> None:
    slope_out.parent.mkdir(parents=True, exist_ok=True)
    for metric_path, out_path in (
        (slope_metric_path, slope_out),
        (aspect_metric_path, aspect_out),
        (relief_metric_path, relief_out),
    ):
        _warp_metric_to_gba_grid(metric_path, out_path)
        with rasterio.open(out_path) as src:
            data = nn_fill(src.read(1), landmask)
            profile = src.profile
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(data, 1)
