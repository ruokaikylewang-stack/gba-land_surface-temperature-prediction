"""Inference-time cost measurement -- wall time, CPU RSS delta, GPU peak
memory -- for the "环境与部署考量" section of the model evaluation report,
which previously had no numbers behind it at all (no benchmarking code
existed anywhere in the repo)."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable

import psutil
import torch


def measure_inference(predict_fn: Callable[[], Any], n_samples: int) -> tuple[Any, dict]:
    proc = psutil.Process(os.getpid())
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    mem_before = proc.memory_info().rss
    t0 = time.perf_counter()
    result = predict_fn()
    t1 = time.perf_counter()
    mem_after = proc.memory_info().rss

    elapsed = t1 - t0
    stats = {
        "n_samples": int(n_samples),
        "inference_seconds_total": elapsed,
        "inference_ms_per_1k_samples": elapsed * 1000.0 / n_samples * 1000.0,
        "cpu_rss_delta_mb": (mem_after - mem_before) / 1e6,
    }
    if torch.cuda.is_available():
        stats["gpu_peak_mem_mb"] = torch.cuda.max_memory_allocated() / 1e6
    return result, stats


def model_size_bytes(path: Path) -> int:
    return path.stat().st_size
