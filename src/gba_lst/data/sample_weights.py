"""Down-weight severely-missing ("lost") months during training.

Months where >=20% of land pixels were missing in the raw LST data get
filled in ``features/lst_gapfill.py::fill_severe_missing`` by extrapolating
from an earlier same-month baseline plus a coarse seasonal growth rate,
rather than by interpolation -- docs/LST数据报告.md flags these for "弱保留
处理: 在之后的机器学习任务中使用低权重" (weak retention: use low weight in
downstream ML). This module implements that weighting.
"""
from __future__ import annotations

import csv

import numpy as np

from ..features.paths import LST_MISSING_STATS_CSV

LOST_MONTH_WEIGHT = 0.3


def load_lost_months() -> set[tuple[int, int]]:
    """(year, month) pairs flagged 是否有效=False in LST_MISSING_STATS_CSV --
    i.e. months >=20% missing, gap-filled by extrapolation rather than
    interpolation."""
    lost = set()
    with open(LST_MISSING_STATS_CSV, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["是否有效"] == "False":
                year, month = row["年月"].split("_")
                lost.add((int(year), int(month)))
    return lost


def month_weights(time: np.ndarray, lost_months: set[tuple[int, int]] | None = None) -> np.ndarray:
    """Per-month-index training weight aligned with lst_list.npy/time_list.npy
    (i.e. ``month_weights(time)[i]`` is month ``time[i]``'s weight): 1.0
    normally, ``LOST_MONTH_WEIGHT`` for severely-missing months."""
    if lost_months is None:
        lost_months = load_lost_months()
    weights = np.ones(len(time), dtype=np.float32)
    for i, (year, month) in enumerate(time):
        if (int(year), int(month)) in lost_months:
            weights[i] = LOST_MONTH_WEIGHT
    return weights
