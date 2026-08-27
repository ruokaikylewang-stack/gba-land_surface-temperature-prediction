#!/usr/bin/env python
"""Stage 3: reproject + crop the raw land-use and DEM rasters onto the LST grid.

    python scripts/features/03_crop_lucc_dem.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gba_lst.features import paths
from gba_lst.features.lucc_dem import crop_and_classify_lucc, crop_dem, lucc_class_statistics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("crop_lucc_dem")


def main() -> None:
    landmask = np.load(paths.LANDMASK_PATH)
    reference_path = next(iter(sorted(paths.LST_CROPPED_DIR.glob("*.tif"))))

    lucc_data = crop_and_classify_lucc(paths.RAW_LUCC_ADF, reference_path, landmask, paths.LUCC_CROPPED_TIF)
    logger.info("land-use raster -> %s", paths.LUCC_CROPPED_TIF)

    stats = lucc_class_statistics(lucc_data, landmask)
    paths.LUCC_STATS_CSV.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(paths.LUCC_STATS_CSV, encoding="utf-8-sig", index=False)
    logger.info("land-use statistics -> %s\n%s", paths.LUCC_STATS_CSV, stats.to_string(index=False))

    crop_dem(paths.RAW_DEM_ADF, reference_path, landmask, paths.DEM_CROPPED_TIF)
    logger.info("DEM raster -> %s", paths.DEM_CROPPED_TIF)


if __name__ == "__main__":
    main()
