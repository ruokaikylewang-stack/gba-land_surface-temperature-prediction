#!/usr/bin/env python
"""Stage 8: per-(year, month) LST climatology + growth-rate rasters.

    python scripts/features/08_climatology.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gba_lst.features import paths
from gba_lst.features.climatology import write_climatology_products

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("climatology")


def main() -> None:
    reference_path = next(iter(sorted(paths.LST_FILLED_DIR.glob("*.tif"))))
    with rasterio.open(reference_path) as src:
        profile = src.profile

    write_climatology_products(
        paths.LST_FILLED_DIR,
        paths.MONTHLY_LST_MEAN_DIR, paths.MONTHLY_LST_STD_DIR,
        paths.YEARLY_GROWTH_DIR, paths.SEASONAL_GROWTH_DIR,
        reference_profile=profile,
    )
    logger.info("climatology products -> %s, %s, %s, %s",
                paths.MONTHLY_LST_MEAN_DIR, paths.MONTHLY_LST_STD_DIR,
                paths.YEARLY_GROWTH_DIR, paths.SEASONAL_GROWTH_DIR)


if __name__ == "__main__":
    main()
