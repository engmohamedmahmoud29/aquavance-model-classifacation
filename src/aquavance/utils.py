"""Reproducibility, device selection and small I/O helpers."""

from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed every random number generator used by the project.

    Parameters
    ----------
    seed:
        Non-negative integer.  Called once at the top of the notebook so the
        split, the augmentation stream and the weight initialisation repeat.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return the best available device (CUDA, Apple MPS or CPU)."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_cuda and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def configure_cpu(threads: Optional[int] = None) -> int:
    """Limit the number of CPU threads PyTorch uses and return the value."""
    if threads is None:
        threads = max(1, min(8, os.cpu_count() or 1))
    torch.set_num_threads(threads)
    return threads


def format_seconds(seconds: float) -> str:
    """Format a duration as ``"12.3s"`` or ``"4m 07s"``."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(int(round(seconds)), 60)
    return f"{minutes}m {rest:02d}s"


@contextmanager
def timer() -> Iterator[dict]:
    """Measure wall-clock time of a block::

    >>> with timer() as t:
    ...     pass
    >>> round(t["seconds"], 3) >= 0
    True
    """
    box: dict = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - start


def save_json(payload: Any, path: str | Path, indent: int = 2) -> Path:
    """Write ``payload`` as UTF-8 JSON, creating parent folders as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=indent, ensure_ascii=False, default=str)
    return path


def load_json(path: str | Path) -> Any:
    """Read a JSON file written by :func:`save_json`."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    """Count (optionally only trainable) parameters of ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
