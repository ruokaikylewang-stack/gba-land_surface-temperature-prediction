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


def load_normalized_features(cfg: DataConfig, mmap_mode: str | None = None) -> np.ndarray:
    """(n_months, H, W, C) float32 array, already standardized upstream.
    ``mmap_mode="r"`` reads windows off disk on demand instead of loading the
    full ~4.9GB array into RAM -- worth it for callers (e.g.
    scripts/detect_anomalies.py) that only ever touch a handful of windows
    at a time on a memory-constrained machine."""
    return np.load(cfg.resolve("normalized_feature_path"), mmap_mode=mmap_mode)


def load_time(cfg: DataConfig) -> np.ndarray:
    """(n_months, 2) array of [year, month]."""
    return np.load(cfg.resolve("time_path"))
