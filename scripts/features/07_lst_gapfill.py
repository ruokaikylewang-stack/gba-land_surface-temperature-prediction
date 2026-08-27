#!/usr/bin/env python
"""Stage 7: fill missing LST pixels (clean months, then severely-missing ones).

    python scripts/features/07_lst_gapfill.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gba_lst.features import paths
from gba_lst.features.lst_gapfill import (
    bootstrap_seasonal_growth_rate, classify_and_fill_clean_months, copy_clean_months_to_final, fill_severe_missing,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("lst_gapfill")


def main() -> None:
    landmask = np.load(paths.LANDMASK_PATH)

    stats = classify_and_fill_clean_months(paths.LST_CROPPED_DIR, paths.LST_GAPFILLED_CLEAN_DIR, landmask)
    paths.LST_MISSING_STATS_CSV.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(paths.LST_MISSING_STATS_CSV, index=False, encoding="utf-8-sig")
    logger.info("missing-rate report -> %s (%d/%d months valid)",
                paths.LST_MISSING_STATS_CSV, stats["是否有效"].sum(), len(stats))

    copy_clean_months_to_final(paths.LST_GAPFILLED_CLEAN_DIR, paths.LST_FILLED_DIR)

    growth_rate = bootstrap_seasonal_growth_rate(paths.LST_FILLED_DIR)
    fill_severe_missing(paths.LST_CROPPED_DIR, paths.LST_FILLED_DIR, landmask, growth_rate)
    logger.info("gap-filled LST -> %s", paths.LST_FILLED_DIR)


if __name__ == "__main__":
    main()
