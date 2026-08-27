#!/usr/bin/env python
"""Stage 6: per-pixel longitude/latitude grids.

    python scripts/features/06_latlon.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gba_lst.features import paths
from gba_lst.features.latlon import write_lonlat_grids

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("latlon")


def main() -> None:
    reference_path = next(iter(sorted(paths.LST_CROPPED_DIR.glob("*.tif"))))
    write_lonlat_grids(reference_path, paths.LON_TIF, paths.LAT_TIF)
    logger.info("lon/lat grids -> %s, %s", paths.LON_TIF, paths.LAT_TIF)


if __name__ == "__main__":
    main()
