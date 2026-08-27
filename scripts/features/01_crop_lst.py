#!/usr/bin/env python
"""Stage 1 (true first step -- landmask.py reads its output): crop the raw
monthly LST rasters down to the Greater Bay Area.

    python scripts/features/01_crop_lst.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gba_lst.features import paths
from gba_lst.features.crop import batch_crop_lst

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("crop_lst")


def main() -> None:
    batch_crop_lst(paths.RAW_LST_DIR, paths.LST_CROPPED_DIR)
    logger.info("cropped LST rasters -> %s", paths.LST_CROPPED_DIR)


if __name__ == "__main__":
    main()
