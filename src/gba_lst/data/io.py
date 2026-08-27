"""Centralized loading of the processed arrays. Every notebook used to repeat
`Project_Root = Path.cwd().parent.parent; np.load(...)` by hand -- this is the
one place that knows the paths.
"""
from __future__ import annotations

import numpy as np

from ..config import DataConfig


def load_landmask(cfg: DataConfig) -> np.ndarray:
    return np.load(cfg.resolve("landmask_path"))


def load_lst(cfg: DataConfig) -> np.ndarray:
    """(n_months, H, W) float64 array of monthly LST."""
    return np.load(cfg.resolve("lst_path"))


def load_normalized_features(cfg: DataConfig) -> np.ndarray:
    """(n_months, H, W, C) float32 array, already standardized upstream."""
    return np.load(cfg.resolve("normalized_feature_path"))


def load_time(cfg: DataConfig) -> np.ndarray:
    """(n_months, 2) array of [year, month]."""
    return np.load(cfg.resolve("time_path"))
