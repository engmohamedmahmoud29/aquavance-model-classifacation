"""Aqua Vance waste classifier.

A small, reproducible image-classification project that sorts the waste filmed
by the Aqua Vance river-cleaning boat's camera into ``plastic`` / ``paper`` /
``other``.

The package is organised in layers so the notebook only orchestrates:

``config``     typed configuration loaded from ``configs/default.yaml``
``utils``      reproducibility, device and I/O helpers
``data``       indexing, resizing cache, stratified splits, PyTorch datasets
``models``     transfer-learning backbone and the from-scratch CNN baseline
``engine``     training / evaluation loops, metrics, resumable checkpoints
``baselines``  the classical (logistic-regression) reference model
``inference``  single-image prediction with per-class probabilities
``plots``      every figure the notebook produces
"""

__version__ = "1.0.0"

__all__ = [
    "config",
    "utils",
    "data",
    "models",
    "engine",
    "baselines",
    "inference",
    "plots",
]
