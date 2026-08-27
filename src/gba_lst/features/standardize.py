"""Stage 10: z-score standardize feature_list.npy -> normalized_feature_list.npy.

Ports notebooks/数据处理&特征提取/特征标准化.ipynb. Categorical/already-bounded
channels (year/month/season codes, land-use one-hot -- see
``feature_dataset.NON_NORMALIZED_CHANNELS``) are left untouched.

Statistics are fit on the training months only, matching
``src/gba_lst/data/splits.py``: with ``window_length=12`` and
``train_end=192`` windowed samples, the last training sample (index 191)
uses raw months [191, 203] as input/target, so months [0, 204) are the ones
actually touched by the training split. The original notebook hardcoded this
as ``total_features[:204]`` with no explanation of where 204 came from; here
it's derived from ``DataConfig`` so it can't silently drift out of sync with
``configs/data.yaml``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import DataConfig
from .feature_dataset import NON_NORMALIZED_CHANNELS


def training_month_cutoff(cfg: DataConfig) -> int:
    return cfg.train_end + cfg.window_length


def standardize_features(feature_list: np.ndarray, train_cutoff: int) -> np.ndarray:
    """feature_list: (n_months, H, W, C) float. Returns the standardized copy."""
    n_months, h, w, c = feature_list.shape
    training = feature_list[:train_cutoff].reshape(train_cutoff * h * w, c)
    flat = feature_list.reshape(n_months * h * w, c)

    mean = np.nanmean(training, axis=0)
    std = np.nanstd(training, axis=0)

    normalized = flat.copy()
    for i in range(c):
        if i not in NON_NORMALIZED_CHANNELS:
            normalized[:, i] = (flat[:, i] - mean[i]) / std[i]
    return normalized.reshape(n_months, h, w, c)


def standardize_and_save(feature_list_path: Path, output_path: Path, train_cutoff: int) -> None:
    feature_list = np.load(feature_list_path).astype(np.float32)
    normalized = standardize_features(feature_list, train_cutoff)
    np.save(output_path, normalized.astype(np.float32))
