#!/usr/bin/env python
"""Stage 5: topographic wetness index. Depends on stage 4's metric DEM/slope.
Requires GDAL and the `whitebox` package.

    python scripts/features/05_twi.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gba_lst.features import paths
from gba_lst.features.twi import compute_twi_metric, fill_and_accumulate_flow, warp_and_fill_twi

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("twi")


def main() -> None:
    landmask = np.load(paths.LANDMASK_PATH)

    fill_and_accumulate_flow(paths.DEM_METRIC_TIF, paths.DEM_FILLED_TIF, paths.FLOW_ACCUM_TIF)
    compute_twi_metric(paths.SLOPE_METRIC_TIF, paths.FLOW_ACCUM_TIF, paths.TWI_METRIC_TIF)
    warp_and_fill_twi(paths.TWI_METRIC_TIF, paths.TWI_TIF, landmask)
    logger.info("TWI -> %s", paths.TWI_TIF)


if __name__ == "__main__":
    main()
