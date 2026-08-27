"""Canonical windowing / land-pixel flattening.

Every model notebook in the old codebase pasted its own copy of `window()`
and `flatten_land()`. This module is the single source of truth; any bug fix
here applies to every model that imports it.
"""
from __future__ import annotations

import numpy as np


def make_lst_windows(lst: np.ndarray, window_length: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Build sliding windows over the raw LST time series.

    lst: (n_months, H, W)
    returns:
      X: (N, H, W, window_length) -- sample i is months [i, i+window_length)
      y: (N, H, W)                -- sample i's target is month i+window_length
    where N = n_months - window_length.
    """
    n_months = lst.shape[0]
    if n_months <= window_length:
        raise ValueError(f"need more than {window_length} months, got {n_months}")
    n_samples = n_months - window_length
    # (N, T, H, W) -> (N, H, W, T)
    stacked = np.stack([lst[i : i + window_length] for i in range(n_samples)], axis=0)
    X = np.moveaxis(stacked, 1, -1)
    y = lst[window_length:]
    return X, y


def flatten_land(feature_stack: np.ndarray, target_stack: np.ndarray, landmask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten a (n_samples, H, W, C) / (n_samples, H, W) pair down to land pixels only.

    Works both for plain per-month features (C = n_features) and for
    windowed LST sequences (C = window_length) -- the last axis is opaque.

    returns X: (n_samples * n_land, C), y: (n_samples * n_land,)
    """
    land_rows, land_cols = np.where(landmask)
    n_samples = feature_stack.shape[0]
    n_channels = feature_stack.shape[-1]
    X_land = feature_stack[:, land_rows, land_cols, :]
    y_land = target_stack[:, land_rows, land_cols]
    return X_land.reshape(n_samples * len(land_rows), n_channels), y_land.reshape(-1)


def land_pixel_indices(landmask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.where(landmask)


def target_weights(month_weight: np.ndarray, window_length: int = 12) -> np.ndarray:
    """Per-windowed-sample weight, sliced the same way ``make_lst_windows``
    slices ``y`` (sample i's target is month i + window_length) -- see
    data/sample_weights.py for how ``month_weight`` itself is derived."""
    return month_weight[window_length:]


def expand_sample_weights(weights: np.ndarray, n_land: int) -> np.ndarray:
    """Broadcast one weight per sample out to one weight per flattened
    land-pixel row, matching flatten_land's sample-major row order."""
    return np.repeat(np.asarray(weights, dtype=np.float32), n_land)


def landmask_bbox(landmask: np.ndarray, pad: int = 5) -> tuple[int, int, int, int]:
    """Bounding box (min_row, max_row, min_col, max_col) around the land
    pixels, padded and clipped to the grid -- used to crop the full grid
    down to the region ConvLSTM/fusion models actually need to look at."""
    rows, cols = np.where(landmask)
    H, W = landmask.shape
    min_row = max(0, int(rows.min()) - pad)
    max_row = min(H, int(rows.max()) + pad)
    min_col = max(0, int(cols.min()) - pad)
    max_col = min(W, int(cols.max()) + pad)
    return min_row, max_row, min_col, max_col
