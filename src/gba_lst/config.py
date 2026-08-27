"""Config loading: one DataConfig shared by every model, one ModelConfig per run."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclasses.dataclass
class DataConfig:
    lst_path: str
    feature_path: str
    normalized_feature_path: str
    landmask_path: str
    time_path: str
    window_length: int = 12
    # Sample-index boundaries over the N = n_months - window_length windowed
    # samples (sample i uses months [i, i+window_length) to predict month
    # i+window_length). See docs in splits.py for how these were chosen.
    train_end: int = 192
    val_end: int = 216
    test_end: int = 264

    def resolve(self, field_name: str) -> Path:
        return PROJECT_ROOT / getattr(self, field_name)


@dataclasses.dataclass
class TrainConfig:
    batch_size: int = 256
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 0.0
    patience: int = 15
    lr_patience: int | None = None  # defaults to max(1, patience // 3) in training/loop.py when unset
    seed: int = 42
    amp: bool = False
    pixel_chunk_size: int = 8000  # only used by chunked full-feature datasets


@dataclasses.dataclass
class ModelConfig:
    name: str
    kind: str  # "sklearn" | "torch_pixel" | "torch_grid"
    feature_mode: str = "lst_only"  # "lst_only" | "full_feature"
    params: dict[str, Any] = dataclasses.field(default_factory=dict)
    train: TrainConfig = dataclasses.field(default_factory=TrainConfig)
    # full_feature only: z-score-standardize channel 0 (year code, raw range
    # ~3-24 for 2003-2018) before feeding it into a torch_pixel model. Every
    # other full_feature channel is already either z-scored upstream or
    # naturally well-scaled (month/season code are sin() outputs in [-1,1],
    # land-use is one-hot 0/1); the raw year code was the one outlier a
    # torch_pixel LSTM/GRU could get thrown off by -- see
    # scripts/train.py::train_torch_pixel. A top-level field, not a `params`
    # entry, because `params` is
    # blindly unpacked as **kwargs into the model constructor (registry.py)
    # and this is a data-preprocessing choice, not a model architecture one.
    normalize_time_channel: bool = False
    # full_feature only: use ALL_FEATURE_CHANNELS (all 30 engineered
    # channels) instead of the default FULL_FEATURE_CHANNELS (22-channel
    # subset, drops channels 17-25 -- see features/feature_dataset.py for
    # why that drop isn't necessarily safe). A top-level field for the same
    # reason as normalize_time_channel: this is a data-preprocessing choice,
    # not a model architecture one, so it doesn't belong in `params`.
    all_feature_channels: bool = False
    # full_feature only: use FULL_FEATURE_CHANNELS_WITH_LST_HISTORY (restores
    # channels 17-21 -- past-1/3/6/12-month LST + past-year mean -- on top of
    # FULL_FEATURE_CHANNELS, while keeping 22-25's std/max/min/median
    # dropped). A narrower alternative to all_feature_channels after that
    # one came back worse than the plain 22-channel baseline -- see
    # features/feature_dataset.py. Ignored if all_feature_channels is also
    # true (that one takes precedence, see scripts/train.py).
    include_lst_history_channels: bool = False
    # full_feature only: use MI_PRUNED_FEATURE_CHANNELS (data-driven pruning
    # via correlation + mutual-info analysis against target LST -- drops 7
    # of the 30 engineered channels, see feature_dataset.py for exactly
    # which and why). Ignored if all_feature_channels or
    # include_lst_history_channels is also true (checked in that order, see
    # scripts/train.py::select_full_feature_channels).
    mi_pruned_channels: bool = False
    # full_feature only: use FULL_FEATURE_CHANNELS_MI_TRIMMED (18 channels --
    # the 22-channel baseline with its 3 weakest channels, per the
    # mutual-info analysis, also removed: aspect sin/cos and LST
    # year-over-year growth rate). Checked after the three flags above, so
    # any of those being true takes precedence (see
    # scripts/train.py::select_full_feature_channels).
    mi_trimmed_channels: bool = False


def load_data_config(path: str | Path | None = None) -> DataConfig:
    path = Path(path) if path else PROJECT_ROOT / "configs" / "data.yaml"
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return DataConfig(**raw)


def load_model_config(path: str | Path) -> ModelConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    train_raw = raw.pop("train", {})
    return ModelConfig(train=TrainConfig(**train_raw), **raw)
