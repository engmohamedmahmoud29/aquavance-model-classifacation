"""Classical reference model: multinomial logistic regression on raw pixels.

A linear model on down-scaled pixels is the cheapest honest baseline: it has no
pretraining, no convolutions and no augmentation, so any gain from the deep
models is measured against something genuinely simple.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .engine import compute_metrics


@dataclass
class BaselineResult:
    """Everything the notebook needs from the classical baseline."""

    metrics: Dict[str, object]
    model: Pipeline
    train_seconds: float
    test_probabilities: np.ndarray
    params: int


def load_pixel_matrix(frame: pd.DataFrame, image_size: int) -> np.ndarray:
    """Load every cached image as a flat ``image_size * image_size * 3`` vector."""
    features = np.zeros((len(frame), image_size * image_size * 3), dtype=np.float32)
    for row, path in enumerate(frame["cache_path"]):
        with Image.open(path) as image:
            array = image.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
        features[row] = np.asarray(array, dtype=np.float32).reshape(-1) / 255.0
    return features


def run_logreg_baseline(
    splits: pd.DataFrame,
    class_names: Sequence[str],
    image_size: int = 32,
    max_iter: int = 300,
    class_weight: str | None = "balanced",
    seed: int = 42,
    log=print,
) -> BaselineResult:
    """Fit and evaluate a multinomial logistic regression on raw pixels.

    Returns
    -------
    BaselineResult
        Metrics, the fitted pipeline, training seconds, the test-set
        probabilities and the number of learned coefficients.
    """
    train = splits[splits["split"] == "train"]
    test = splits[splits["split"] == "test"]

    started = time.perf_counter()
    x_train = load_pixel_matrix(train, image_size)
    x_test = load_pixel_matrix(test, image_size)
    y_train = train["label"].to_numpy()
    y_test = test["label"].to_numpy()

    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=max_iter,
                    class_weight=class_weight,
                    random_state=seed,
                    n_jobs=1,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    seconds = time.perf_counter() - started

    probabilities = pipeline.predict_proba(x_test)
    metrics = compute_metrics(y_test, probabilities, class_names)
    coefficients = pipeline.named_steps["model"].coef_
    parameters = int(coefficients.size + pipeline.named_steps["model"].intercept_.size)
    log(
        f"[logreg] accuracy {metrics['accuracy']:.3f} macro-F1 {metrics['macro_f1']:.3f} "
        f"({seconds:.1f}s, {image_size}x{image_size} pixels)"
    )
    return BaselineResult(
        metrics=metrics,
        model=pipeline,
        train_seconds=seconds,
        test_probabilities=probabilities,
        params=parameters,
    )
