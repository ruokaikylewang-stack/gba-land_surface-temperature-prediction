"""Shared train/validate loop for every torch model (RNNs, ConvLSTM, fusion
networks). One implementation instead of one copy per notebook means the
device-handling bug (hardcoded ``"cuda"``, no CPU fallback) and the
val/test-leakage bug (test set used for checkpoint selection) can't
reappear independently in each model's training code.
"""
from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch

from .metrics import masked_mse_loss

logger = logging.getLogger(__name__)

Batches = Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


@dataclasses.dataclass
class TrainResult:
    best_val_loss: float
    best_epoch: int
    stopped_epoch: int
    history: list[dict]


def train_torch_model(
    model: torch.nn.Module,
    device: torch.device,
    train_batches_fn: Callable[[], Batches],
    val_batches: Batches,
    checkpoint_dir: Path,
    epochs: int,
    lr: float,
    weight_decay: float = 0.0,
    patience: int = 15,
    lr_patience: int | None = None,
    mask: torch.Tensor | None = None,
    amp: bool = False,
) -> TrainResult:
    """``train_batches_fn`` is called fresh at the start of every epoch (so it
    can be a plain DataLoader, or a generator that streams chunked data --
    see data/datasets.py's chunked full-feature loader). ``val_batches`` is
    reused as-is every epoch, so it must be re-iterable (a list or a
    DataLoader), never a one-shot generator -- otherwise validation would
    silently run on nothing after the first epoch.

    Every batch is a (X, y, weight) triple -- ``weight`` is a per-sample
    training weight (e.g. down-weighting severely-missing/gap-filled months,
    see data/sample_weights.py); pass all-ones when no down-weighting
    applies (this is what data/datasets.py's builders default to).

    ``lr_patience`` defaults to ``max(1, patience // 3)`` (unchanged
    long-standing behavior) when not given. That tie to the early-stopping
    patience is too aggressive for noisier-training models (e.g.
    convlstm_new's multiscale mode): a model whose val loss swings more
    epoch-to-epoch triggers LR halvings much more often, and can have its
    learning rate crushed to a small fraction of the start before it's had a
    real chance to converge, well before early stopping would even trigger.
    Pass an explicit ``lr_patience`` to decouple the two.
    """
    model.to(device)
    use_amp = amp and device.type == "cuda"
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=lr_patience if lr_patience is not None else max(1, patience // 3)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    mask = mask.to(device) if mask is not None else None

    def criterion(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return masked_mse_loss(pred, target, mask=mask, weight=weight)

    def run_epoch(batches: Batches, train: bool) -> float:
        model.train(train)
        total_loss, n_batches = 0.0, 0
        for X, y, w in batches:
            X, y, w = X.to(device, non_blocking=True), y.to(device, non_blocking=True), w.to(device, non_blocking=True)
            with torch.set_grad_enabled(train):
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    pred = model(X)
                    loss = criterion(pred, y, w)
                if train:
                    optimizer.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            total_loss += loss.item()
            n_batches += 1
        return total_loss / max(1, n_batches)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val, best_epoch, no_improve = float("inf"), -1, 0
    history: list[dict] = []
    stopped_epoch = epochs

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(train_batches_fn(), train=True)
        with torch.no_grad():
            val_loss = run_epoch(val_batches, train=False)
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": current_lr})

        improved = val_loss < best_val - 1e-6
        if improved:
            best_val, best_epoch, no_improve = val_loss, epoch, 0
            torch.save(model.state_dict(), checkpoint_dir / "best_model.pt")
        else:
            no_improve += 1
        torch.save(model.state_dict(), checkpoint_dir / "last_model.pt")

        logger.info(
            "epoch %4d/%d | train_loss %.6f | val_loss %.6f | lr %.2e%s",
            epoch, epochs, train_loss, val_loss, current_lr, " *" if improved else "",
        )

        if no_improve >= patience:
            logger.info("early stopping at epoch %d (no val improvement for %d epochs)", epoch, patience)
            stopped_epoch = epoch
            break

    return TrainResult(best_val_loss=best_val, best_epoch=best_epoch, stopped_epoch=stopped_epoch, history=history)


def predict_in_batches(model: torch.nn.Module, X: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    """Run inference in chunks instead of one forward pass over the whole
    array -- pushing an entire multi-million-row test set through the model
    at once is exactly what caused the CUDA OOM this replaced."""
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, X.shape[0], batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(X[start : start + batch_size], dtype=np.float32)).to(device)
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs, axis=0)
