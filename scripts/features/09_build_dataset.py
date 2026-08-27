#!/usr/bin/env python
"""Stage 9: assemble feature_list.npy / lst_list.npy / time_list.npy.

    python scripts/features/09_build_dataset.py

This is the long-running stage: it builds a (H, W, 31) grid for all 276
target months (2002-01..2024-12), each requiring a handful of raster reads.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gba_lst.features import paths
from gba_lst.features.feature_dataset import StaticRasters, build_time_series

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("build_dataset")


def main() -> None:
    static = StaticRasters.load()
    lst_list, feature_list, time_list = build_time_series(
        year_range=range(2002, 2025),
        month_range=range(1, 13),
        static=static,
        final_dir=paths.LST_FILLED_DIR,
        monthly_mean_dir=paths.MONTHLY_LST_MEAN_DIR,
        monthly_std_dir=paths.MONTHLY_LST_STD_DIR,
        yearly_growth_dir=paths.YEARLY_GROWTH_DIR,
        seasonal_growth_dir=paths.SEASONAL_GROWTH_DIR,
    )

    paths.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    np.save(paths.LST_LIST_PATH, np.array(lst_list))
    np.save(paths.FEATURE_LIST_PATH, np.array(feature_list))
    np.save(paths.TIME_LIST_PATH, np.array(time_list))
    logger.info("wrote %s, %s, %s (%d months)", paths.LST_LIST_PATH, paths.FEATURE_LIST_PATH, paths.TIME_LIST_PATH,
                len(time_list))


if __name__ == "__main__":
    main()
