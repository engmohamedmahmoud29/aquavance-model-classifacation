"""Presentation layer: English labels, confidence bands and figure captions.

Every string the interface shows is declared here so the templates stay free
of copy and the class list can change in ``configs/default.yaml`` without
touching markup.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

#: Display names of the target classes.
CLASS_LABELS: Dict[str, str] = {
    "plastic": "Plastic",
    "paper": "Paper",
    "other": "Other",
    "nothing": "Nothing here",
    "empty": "Nothing here",
    "uncertain": "Uncertain",
}

#: Display names of the three compared models.
MODEL_LABELS: Dict[str, str] = {
    "MobileNetV3-Small transfer (128px)": "MobileNetV3-Small (transfer, 128 px)",
    "CNN from scratch (64px)": "CNN from scratch (64 px)",
    "Logistic Regression (32px)": "Logistic regression (32 px)",
}

#: Confusion-matrix tabs: (key, label, filename).
CONFUSION_FIGURES: Tuple[Tuple[str, str, str], ...] = (
    ("transfer", "MobileNetV3-Small", "06_confusion_transfer.png"),
    ("cnn", "CNN from scratch", "06_confusion_cnn.png"),
    ("logreg", "Logistic regression", "06_confusion_logreg.png"),
)


@dataclass(frozen=True)
class FigureSpec:
    """One figure shown on the results screen."""

    filename: str
    title: str
    note: str


@dataclass(frozen=True)
class FigureGroup:
    """A titled group of figures."""

    title: str
    note: str
    figures: Tuple[FigureSpec, ...]


#: Figures the results screen shows, in order.
FIGURE_GROUPS: Tuple[FigureGroup, ...] = (
    FigureGroup(
        title="Training curves",
        note="Loss, validation accuracy and validation macro-F1 per epoch.",
        figures=(
            FigureSpec(
                "05_training_curves.png",
                "Training curves",
                "One panel per metric; each line is one model.",
            ),
        ),
    ),
)


def class_label(class_name: str) -> str:
    """Return the display name of ``class_name`` (falls back to the raw key)."""
    return CLASS_LABELS.get(class_name, class_name)


def model_label(model_name: str) -> str:
    """Return the display name of a comparison model."""
    return MODEL_LABELS.get(model_name, model_name)


def confidence_band(confidence: float) -> Tuple[str, str]:
    """Map a probability onto a three-level qualitative band.

    Returns ``(key, label)`` where ``key`` is ``high``, ``medium`` or ``low``.
    """
    if confidence >= 0.80:
        return "high", "High confidence"
    if confidence >= 0.60:
        return "medium", "Moderate confidence"
    return "low", "Low confidence"


def sorted_scores(probabilities: Dict[str, float]) -> List[Tuple[str, float]]:
    """Return ``(class, probability)`` pairs ordered high to low."""
    return sorted(probabilities.items(), key=lambda item: item[1], reverse=True)


def percent(value: float, digits: int = 1) -> str:
    """Format ``0.8148`` as ``81.5%``."""
    return f"{value * 100:.{digits}f}%"


def thousands(value: int | float) -> str:
    """Format ``1520931`` as ``1,520,931``."""
    return f"{int(value):,}"


def duration(seconds: float) -> str:
    """Format a duration in seconds, e.g. ``106`` as ``1 min 46 s``."""
    if seconds < 60:
        return f"{seconds:.0f} s"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)} min {rest:.0f} s"
