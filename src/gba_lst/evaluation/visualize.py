"""Prediction/truth/error maps and scatter plots for a single test sample."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_prediction_panel(
    y_true_2d: np.ndarray, y_pred_2d: np.ndarray, mask_2d: np.ndarray, out_path: Path, r2: float | None = None
) -> None:
    mask_2d = mask_2d.astype(bool)
    true_m = np.where(mask_2d, y_true_2d, np.nan)
    pred_m = np.where(mask_2d, y_pred_2d, np.nan)
    err_m = np.where(mask_2d, np.abs(y_true_2d - y_pred_2d), np.nan)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    im0 = axes[0].imshow(true_m, cmap="coolwarm")
    axes[0].set_title("Ground truth")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(pred_m, cmap="coolwarm")
    axes[1].set_title("Prediction")
    plt.colorbar(im1, ax=axes[1])

    im2 = axes[2].imshow(err_m, cmap="Reds")
    axes[2].set_title("Absolute error")
    plt.colorbar(im2, ax=axes[2])

    axes[3].scatter(y_true_2d[mask_2d], y_pred_2d[mask_2d], alpha=0.3, s=1)
    lo = min(y_true_2d[mask_2d].min(), y_pred_2d[mask_2d].min())
    hi = max(y_true_2d[mask_2d].max(), y_pred_2d[mask_2d].max())
    axes[3].plot([lo, hi], [lo, hi], "r--", linewidth=2)
    axes[3].set_xlabel("Ground truth")
    axes[3].set_ylabel("Prediction")
    axes[3].set_title(f"Scatter (R2={r2:.3f})" if r2 is not None else "Scatter")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_learning_curve(
    x_values: list, train_values: list, val_values: list, x_label: str, y_label: str, out_path: Path, title: str | None = None
) -> None:
    """Generic train-vs-val curve: per-epoch loss for torch models, per-round
    RMSE for xgboost, per-tree-count RMSE for random forest, or per-train-size
    RMSE for linear regression -- whichever axis is the meaningful "more
    training" axis for that model."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(x_values, train_values, marker="o", label="train")
    ax.plot(x_values, val_values, marker="o", label="val")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if title:
        ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_scatter(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path, r2: float | None = None) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, alpha=0.15, s=1)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5)
    ax.set_xlabel("Ground truth")
    ax.set_ylabel("Prediction")
    if r2 is not None:
        ax.set_title(f"R2={r2:.3f}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
