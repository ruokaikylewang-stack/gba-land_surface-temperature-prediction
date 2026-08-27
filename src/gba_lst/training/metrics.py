"""Evaluation metrics and the masked training loss, in one place so every
model reports the same numbers the same way."""
from __future__ import annotations

import dataclasses

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclasses.dataclass
class Metrics:
    rmse: float
    mae: float
    r2: float
    bias: float
    mape: float
    n: int

    def as_dict(self) -> dict[str, float]:
        return dataclasses.asdict(self)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))
    mape = float(np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100)
    return Metrics(rmse=rmse, mae=mae, r2=r2, bias=bias, mape=mape, n=len(y_true))


def masked_mse_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, weight: torch.Tensor | None = None
) -> torch.Tensor:
    """Mean-squared error restricted to pixels where ``mask`` is truthy
    (e.g. land pixels only, excluding ocean/no-data), optionally scaled by a
    per-sample ``weight`` (e.g. down-weighting severely-missing/gap-filled
    months -- see data/sample_weights.py).

    ``mask`` may be a plain (H, W) spatial mask broadcast over batch/channel
    dims -- it's prepended with singleton dims to line up with ``pred``.
    ``weight`` is one value per sample (pred's leading/batch dim) -- it's
    appended with singleton dims instead, since it varies over the batch
    axis rather than the spatial axes. Both are expanded to ``pred``'s full
    shape *before* summing, so the valid-element count -- and therefore the
    loss magnitude -- doesn't silently shrink as batch size grows (the
    original notebooks' version of this loss divided by the un-broadcast
    mask sum, so the same land mask produced a loss that scaled with batch
    size instead of a true per-pixel mean)."""
    combined = torch.ones_like(pred)
    if mask is not None:
        if mask.dim() < pred.dim():
            mask = mask.view((1,) * (pred.dim() - mask.dim()) + mask.shape)
        combined = combined * mask.expand_as(pred)
    if weight is not None:
        if weight.dim() < pred.dim():
            weight = weight.view(weight.shape + (1,) * (pred.dim() - weight.dim()))
        combined = combined * weight.expand_as(pred)
    diff = (pred - target) ** 2 * combined
    valid = combined.sum()
    return diff.sum() / (valid + 1e-8)
