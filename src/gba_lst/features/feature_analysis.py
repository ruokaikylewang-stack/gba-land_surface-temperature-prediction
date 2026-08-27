"""Exploratory feature-selection analysis: correlation + mutual information
against LST, sampled at random (pixel, year, month) points.

Ports (the working parts of) notebooks/数据处理&特征提取/特征分析.ipynb. Not part of
the pipeline -- nothing downstream reads this module's output, it exists to
inform a human judgment call about feature selection. The original notebook
built its own 25-channel feature schema that predates (and disagrees with)
the real 30-channel one in feature_dataset.py; this samples the real schema
instead, so the correlations/MI scores are actually about the features the
models are trained on. It also seeds the pixel sampler (the original called
unseeded ``random.randint`` right next to a ``mutual_info_regression(...,
random_state=42)`` call two cells later -- one reproducible source, one not).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .feature_dataset import FEATURE_CHANNEL_NAMES, StaticRasters, build_feature_grid


def sample_feature_target_pairs(
    n_samples: int,
    landmask: np.ndarray,
    final_dir: Path,
    monthly_mean_dir: Path,
    monthly_std_dir: Path,
    yearly_growth_dir: Path,
    seasonal_growth_dir: Path,
    year_range: range = range(2000, 2025),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns X (n_samples, 30), y (n_samples,) -- drops any sample whose
    feature vector contains a NaN (e.g. months too close to the start of the
    series to have a full 12-month history)."""
    rng = np.random.default_rng(seed)
    land_rows, land_cols = np.where(landmask)
    static = StaticRasters.load()

    X = np.full((n_samples, len(FEATURE_CHANNEL_NAMES)), np.nan)
    y = np.full(n_samples, np.nan)
    filled = 0
    while filled < n_samples:
        pixel = rng.integers(0, len(land_rows))
        i, j = land_rows[pixel], land_cols[pixel]
        year = int(rng.integers(year_range.start, year_range.stop))
        month = int(rng.integers(1, 13))

        grid = build_feature_grid(
            str(year), f"{month:02d}", static, final_dir,
            monthly_mean_dir, monthly_std_dir, yearly_growth_dir, seasonal_growth_dir,
        )
        sample = grid[:, i, j]
        if np.any(np.isnan(sample)):
            continue
        X[filled] = sample[: len(FEATURE_CHANNEL_NAMES)]
        y[filled] = sample[len(FEATURE_CHANNEL_NAMES)]
        filled += 1
    return X, y


def correlation_matrix(X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(np.column_stack([X, y]), columns=[*FEATURE_CHANNEL_NAMES, "LST"])
    return df.corr(method="pearson")


def mutual_information(X: np.ndarray, y: np.ndarray, seed: int = 42) -> pd.Series:
    from sklearn.feature_selection import mutual_info_regression

    scores = mutual_info_regression(X, y, random_state=seed)
    return pd.Series(scores, index=FEATURE_CHANNEL_NAMES).sort_values(ascending=False)


def low_variance_channels(X: np.ndarray, threshold: float = 0.01) -> list[str]:
    variances = np.var(X, axis=0)
    return [name for name, v in zip(FEATURE_CHANNEL_NAMES, variances) if v < threshold]


def high_correlation_pairs(corr: pd.DataFrame, threshold: float = 0.9) -> list[tuple[str, str, float]]:
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if abs(corr.iloc[i, j]) > threshold:
                pairs.append((cols[i], cols[j], float(corr.iloc[i, j])))
    return pairs
