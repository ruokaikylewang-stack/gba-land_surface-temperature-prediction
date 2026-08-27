#!/usr/bin/env python
"""Stage 10: z-score standardize feature_list.npy -> normalized_feature_list.npy.

    python scripts/features/10_standardize.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gba_lst.config import load_data_config
from gba_lst.features import paths
from gba_lst.features.standardize import standardize_and_save, training_month_cutoff

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("standardize")


def main() -> None:
    data_cfg = load_data_config()
    cutoff = training_month_cutoff(data_cfg)
    standardize_and_save(paths.FEATURE_LIST_PATH, paths.NORMALIZED_FEATURE_LIST_PATH, cutoff)
    logger.info("standardized (fit on months [0, %d)) -> %s", cutoff, paths.NORMALIZED_FEATURE_LIST_PATH)


if __name__ == "__main__":
    main()
