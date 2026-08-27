#!/usr/bin/env python
"""Stage 1: build the land/ocean mask from the cropped monthly LST rasters.

    python scripts/features/01_build_landmask.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gba_lst.features import paths
from gba_lst.features.landmask import build_landmask

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("build_landmask")


def main() -> None:
    landmask = build_landmask(paths.LST_CROPPED_DIR)
    paths.LANDMASK_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(paths.LANDMASK_PATH, landmask)
    logger.info("landmask: %d/%d land pixels (%.1f%%) -> %s", landmask.sum(), landmask.size,
                100 * landmask.sum() / landmask.size, paths.LANDMASK_PATH)


if __name__ == "__main__":
    main()
