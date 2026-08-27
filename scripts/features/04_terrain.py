#!/usr/bin/env python
"""Stage 4: slope, aspect and terrain relief from the cropped DEM. Requires GDAL.

    python scripts/features/04_terrain.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gba_lst.features import paths
from gba_lst.features.terrain import (
    compute_relief, compute_slope_aspect, warp_dem_to_metric, warp_terrain_features_to_gba_grid,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("terrain")


def main() -> None:
    landmask = np.load(paths.LANDMASK_PATH)

    warp_dem_to_metric(paths.DEM_CROPPED_TIF, paths.DEM_METRIC_TIF)
    compute_slope_aspect(paths.DEM_METRIC_TIF, paths.SLOPE_METRIC_TIF, paths.ASPECT_METRIC_TIF)
    compute_relief(paths.DEM_METRIC_TIF, paths.RELIEF_METRIC_TIF)
    warp_terrain_features_to_gba_grid(
        paths.SLOPE_METRIC_TIF, paths.ASPECT_METRIC_TIF, paths.RELIEF_METRIC_TIF,
        paths.SLOPE_TIF, paths.ASPECT_TIF, paths.RELIEF_TIF, landmask,
    )
    logger.info("terrain features -> %s, %s, %s", paths.SLOPE_TIF, paths.ASPECT_TIF, paths.RELIEF_TIF)


if __name__ == "__main__":
    main()
