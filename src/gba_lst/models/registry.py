"""name -> constructor mapping. ``ModelConfig.name`` identifies the
*architecture* (e.g. "lstm"); the run/display name (e.g. "lstm_full") is the
config file's stem, since the same architecture is reused by both the
LST-only and full-feature configs with different ``params``.
"""
from __future__ import annotations

from typing import Any, Callable

from ..config import ModelConfig
from .baselines import build_linear_regression, build_random_forest, build_xgboost
from .convlstm import ConvLSTM
from .fusion import ST_AFN, ST_AFN_Lite
from .recurrent import GRUModel, LSTMModel

_SKLEARN_BUILDERS: dict[str, Callable[[dict], Any]] = {
    "linear_regression": build_linear_regression,
    "random_forest": build_random_forest,
    "xgboost": build_xgboost,
}

_TORCH_CLASSES: dict[str, type] = {
    "lstm": LSTMModel,
    "gru": GRUModel,
    "convlstm": ConvLSTM,
    "fusion_st_afn": ST_AFN,
    "fusion_st_afn_lite": ST_AFN_Lite,
}


def build_model(cfg: ModelConfig):
    if cfg.kind == "sklearn":
        return _SKLEARN_BUILDERS[cfg.name](cfg.params)
    if cfg.kind in ("torch_pixel", "torch_grid"):
        return _TORCH_CLASSES[cfg.name](**cfg.params)
    raise ValueError(f"unknown model kind: {cfg.kind!r}")
