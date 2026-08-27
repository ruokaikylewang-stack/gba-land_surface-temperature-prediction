#!/usr/bin/env python
"""Exploratory feature-selection analysis (correlation + mutual information).

Not part of the pipeline -- nothing downstream reads this script's output.

    python scripts/features/11_feature_analysis.py --n-samples 1000
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gba_lst.features import paths
from gba_lst.features.feature_analysis import (
    correlation_matrix, high_correlation_pairs, low_variance_channels, mutual_information,
    sample_feature_target_pairs,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("feature_analysis")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    landmask = np.load(paths.LANDMASK_PATH)
    X, y = sample_feature_target_pairs(
        args.n_samples, landmask, paths.LST_FILLED_DIR,
        paths.MONTHLY_LST_MEAN_DIR, paths.MONTHLY_LST_STD_DIR,
        paths.YEARLY_GROWTH_DIR, paths.SEASONAL_GROWTH_DIR, seed=args.seed,
    )

    corr = correlation_matrix(X, y)
    logger.info("high-correlation (|r|>0.9) feature pairs: %s", high_correlation_pairs(corr))
    logger.info("low-variance (<0.01) channels: %s", low_variance_channels(X))
    mi = mutual_information(X, y, seed=args.seed)
    logger.info("mutual information with LST (top 20):\n%s", mi.head(20).to_string())


if __name__ == "__main__":
    main()
