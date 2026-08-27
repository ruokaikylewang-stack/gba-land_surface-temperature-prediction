"""Fit-on-train-only scaling for the raw LST channel(s).

`normalized_feature_list.npy` is already standardized upstream (see
scripts/features/10_standardize.py), so models that consume it need
no further scaling. But every LST-only / LST+features model in the old
codebase also fed *raw* LST values (roughly 0-36 degC) as an input channel,
with no scaling, or -- worse -- an ad-hoc min-max fit independently on train
and test (see 改进后融合网络.ipynb's `normalize_data`, which computed min/max
from whichever tensor was passed in, including the test set). This module
fits once on train and reuses the same statistics everywhere.

Two scaler types because ``ST_AFN`` ends in a ``Sigmoid`` (output
forced to (0,1), so its target must be min-max scaled to [0,1]), while every
other model has an unbounded linear output head (z-score standardization is
the better fit).
"""
from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class Standardizer:
    mean: float
    std: float

    def apply(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def invert(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean


@dataclasses.dataclass(frozen=True)
class MinMaxScaler:
    min: float
    max: float

    def apply(self, x: np.ndarray) -> np.ndarray:
        return (x - self.min) / (self.max - self.min + 1e-8)

    def invert(self, x: np.ndarray) -> np.ndarray:
        return x * (self.max - self.min + 1e-8) + self.min


def fit_standardizer(train_values: np.ndarray) -> Standardizer:
    mean = float(np.mean(train_values))
    std = float(np.std(train_values))
    return Standardizer(mean=mean, std=max(std, 1e-8))


def fit_minmax(train_values: np.ndarray) -> MinMaxScaler:
    return MinMaxScaler(min=float(np.min(train_values)), max=float(np.max(train_values)))
