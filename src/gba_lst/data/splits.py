"""Single source of truth for the train/val/test boundary.

With window_length=12 there are N = n_months - window_length windowed
samples; sample i uses months [i, i+window_length) to predict month
i+window_length.

    train: samples [0, train_end)              -> targets months [T, train_end+T)
    val:   samples [train_end, val_end)         -> targets months [train_end+T, val_end+T)
    test:  samples [val_end, test_end)          -> targets months [val_end+T, test_end+T)

Every model -- windowed (RNN/ConvLSTM/fusion) or plain per-month
(linear regression/random forest/XGBoost) -- is scored on exactly the
same set of target months, because `target_month_splits` is just
`windowed_sample_splits` shifted by `window_length`. That's what makes
cross-model comparison in outputs/tables/model_comparison.csv valid.
"""
from __future__ import annotations

import dataclasses

from ..config import DataConfig


@dataclasses.dataclass(frozen=True)
class Splits:
    train: range
    val: range
    test: range

    def __post_init__(self) -> None:
        for name, r in (("train", self.train), ("val", self.val), ("test", self.test)):
            if r.step != 1 or r.start >= r.stop:
                raise ValueError(f"{name} split must be a non-empty contiguous range, got {r}")
        if not (self.train.stop == self.val.start and self.val.stop == self.test.start):
            raise ValueError(
                "splits must be contiguous and chronological: "
                f"train={self.train}, val={self.val}, test={self.test}"
            )


def windowed_sample_splits(cfg: DataConfig) -> Splits:
    """Sample-index ranges into the N windowed samples (see make_lst_windows)."""
    return Splits(
        train=range(0, cfg.train_end),
        val=range(cfg.train_end, cfg.val_end),
        test=range(cfg.val_end, cfg.test_end),
    )


def target_month_splits(cfg: DataConfig) -> Splits:
    """Raw month-index ranges for the *target* month, for models that consume
    a single month of features directly (no windowing)."""
    T = cfg.window_length
    return Splits(
        train=range(T, cfg.train_end + T),
        val=range(cfg.train_end + T, cfg.val_end + T),
        test=range(cfg.val_end + T, cfg.test_end + T),
    )
