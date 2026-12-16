"""Read the notebook's reports into typed objects for the results screen.

Nothing here recomputes a metric: the numbers are exactly the ones written by
the training run (``reports/metrics.json``, ``reports/comparison.csv`` and
``artifacts/splits.csv``).  The files are re-read only when their modification
time changes, so the screen always shows the current run.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..presentation import (
    CONFUSION_FIGURES,
    FIGURE_GROUPS,
    FigureGroup,
    class_label,
    model_label,
)
from ..settings import DashboardSettings


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PerClassScore:
    """Precision / recall / F1 for one class on the test set."""

    name: str
    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class ModelReport:
    """Every test-set number of one model."""

    name: str
    label: str
    accuracy: float
    macro_f1: float
    weighted_f1: float
    top2_accuracy: float
    log_loss: float
    support: int
    params: int
    train_seconds: float
    inference_ms: float
    per_class: Tuple[PerClassScore, ...]
    confusion: Tuple[Tuple[int, ...], ...]
    class_names: Tuple[str, ...]


@dataclass(frozen=True)
class ComparisonRow:
    """One row of the model comparison table."""

    name: str
    label: str
    params: int
    train_seconds: float
    inference_ms: float
    accuracy: float
    macro_f1: float
    weighted_f1: float
    top2_accuracy: float
    per_class_f1: Dict[str, float]
    is_best: bool


@dataclass(frozen=True)
class DatasetSummary:
    """How the images were split, straight from ``artifacts/splits.csv``."""

    total: int
    splits: Tuple[str, ...]
    classes: Tuple[str, ...]
    counts: Dict[Tuple[str, str], int]
    split_totals: Dict[str, int]
    class_totals: Dict[str, int]
    sources: Tuple[Tuple[str, str, int], ...]

    def count(self, split: str, class_name: str) -> int:
        """Number of images of ``class_name`` in ``split``."""
        return self.counts.get((split, class_name), 0)

    def source_rows(self) -> List[Tuple[str, str, int]]:
        """Source classes ordered from the largest group to the smallest."""
        return sorted(self.sources, key=lambda row: row[2], reverse=True)


@dataclass(frozen=True)
class ResolvedFigure:
    """A figure that exists on disk, with the URL the page loads."""

    filename: str
    title: str
    note: str
    url: str


@dataclass(frozen=True)
class ResolvedGroup:
    """A results-screen section whose figures exist on disk."""

    title: str
    note: str
    figures: Tuple[ResolvedFigure, ...]


@dataclass(frozen=True)
class ReportsBundle:
    """Everything the results screen needs, loaded once per file change."""

    models: Dict[str, ModelReport]
    comparison: Tuple[ComparisonRow, ...]
    dataset: DatasetSummary
    best_model: str
    figure_groups: Tuple[ResolvedGroup, ...]
    confusion_tabs: Tuple[Tuple[str, str, str], ...]
    generated_at: str


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def _read_metrics(path: Path) -> Dict[str, ModelReport]:
    """Parse ``reports/metrics.json`` into :class:`ModelReport` objects."""
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    models: Dict[str, ModelReport] = {}
    for name, entry in payload.items():
        metrics = entry.get("metrics", {})
        per_class = tuple(
            PerClassScore(
                name=class_name,
                label=class_label(class_name),
                precision=float(values.get("precision", 0.0)),
                recall=float(values.get("recall", 0.0)),
                f1=float(values.get("f1", 0.0)),
                support=int(values.get("support", 0)),
            )
            for class_name, values in metrics.get("per_class", {}).items()
        )
        models[name] = ModelReport(
            name=name,
            label=model_label(name),
            accuracy=float(metrics.get("accuracy", 0.0)),
            macro_f1=float(metrics.get("macro_f1", 0.0)),
            weighted_f1=float(metrics.get("weighted_f1", 0.0)),
            top2_accuracy=float(metrics.get("top2_accuracy", 0.0)),
            log_loss=float(metrics.get("log_loss", 0.0)),
            support=int(metrics.get("support", 0)),
            params=int(entry.get("params", 0)),
            train_seconds=float(entry.get("train_seconds", 0.0)),
            inference_ms=float(entry.get("inference_ms", 0.0)),
            per_class=per_class,
            confusion=tuple(tuple(int(cell) for cell in row) for row in metrics.get("confusion_matrix", [])),
            class_names=tuple(metrics.get("class_names", [])),
        )
    return models


def _read_comparison(path: Path, models: Dict[str, ModelReport]) -> Tuple[ComparisonRow, ...]:
    """Parse ``reports/comparison.csv`` and mark the best model by macro-F1."""
    with open(path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return ()

    best = max(rows, key=lambda row: float(row["macro_f1"]))["model"]
    parsed: List[ComparisonRow] = []
    for row in rows:
        name = row["model"]
        per_class_f1 = {
            "plastic": float(row.get("plastic_f1", 0.0)),
            "paper": float(row.get("paper_f1", 0.0)),
            "other": float(row.get("other_f1", 0.0)),
        }
        parsed.append(
            ComparisonRow(
                name=name,
                label=model_label(name),
                params=int(float(row["params"])),
                train_seconds=float(row["train_seconds"]),
                inference_ms=float(row["inference_ms_per_image"]),
                accuracy=float(row["accuracy"]),
                macro_f1=float(row["macro_f1"]),
                weighted_f1=float(row["weighted_f1"]),
                top2_accuracy=float(row["top2_accuracy"]),
                per_class_f1=per_class_f1,
                is_best=name == best,
            )
        )
    parsed.sort(key=lambda item: item.macro_f1, reverse=True)
    return tuple(parsed)


def _read_splits(path: Path) -> DatasetSummary:
    """Count images per split and class from ``artifacts/splits.csv``."""
    counts: Dict[Tuple[str, str], int] = {}
    sources: Dict[str, Tuple[str, int]] = {}
    split_totals: Dict[str, int] = {}
    class_totals: Dict[str, int] = {}
    total = 0

    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            split = row["split"]
            class_name = row["class_name"]
            counts[(split, class_name)] = counts.get((split, class_name), 0) + 1
            split_totals[split] = split_totals.get(split, 0) + 1
            class_totals[class_name] = class_totals.get(class_name, 0) + 1
            source = row["source_class"]
            target, seen = sources.get(source, (class_name, 0))
            sources[source] = (target, seen + 1)
            total += 1

    order = [name for name in ("train", "val", "test") if name in split_totals]
    order += [name for name in split_totals if name not in order]
    classes = tuple(sorted(class_totals, key=lambda name: class_totals[name], reverse=True))
    return DatasetSummary(
        total=total,
        splits=tuple(order),
        classes=classes,
        counts=counts,
        split_totals=split_totals,
        class_totals=class_totals,
        sources=tuple((source, target, count) for source, (target, count) in sources.items()),
    )


def _empty_summary() -> DatasetSummary:
    """Placeholder dataset summary for a clone without ``artifacts/splits.csv``."""
    return DatasetSummary(
        total=0,
        splits=(),
        classes=(),
        counts={},
        split_totals={},
        class_totals={},
        sources=(),
    )


def _resolve_figures(figures_dir: Path) -> Tuple[ResolvedGroup, ...]:
    """Keep only the figures that exist, so a partial run never shows a broken image."""
    groups: List[ResolvedGroup] = []
    for group in FIGURE_GROUPS:
        present = tuple(
            ResolvedFigure(
                filename=figure.filename,
                title=figure.title,
                note=figure.note,
                url=f"/figures/{figure.filename}",
            )
            for figure in group.figures
            if (figures_dir / figure.filename).exists()
        )
        if present:
            groups.append(ResolvedGroup(title=group.title, note=group.note, figures=present))
    return tuple(groups)


def _resolve_confusions(figures_dir: Path) -> Tuple[Tuple[str, str, str], ...]:
    """Confusion-matrix tabs whose PNG exists."""
    return tuple(
        (key, label, f"/figures/{filename}")
        for key, label, filename in CONFUSION_FIGURES
        if (figures_dir / filename).exists()
    )


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
class ReportsService:
    """Loads the reports, reloading only when a source file changes."""

    def __init__(self, settings: DashboardSettings) -> None:
        self._settings = settings
        self._cache: Optional[ReportsBundle] = None
        self._stamp: Optional[Tuple[Tuple[str, float], ...]] = None

    def _current_stamp(self) -> Tuple[Tuple[str, float], ...]:
        paths: Sequence[Path] = (
            Path(str(self._settings.metrics)),
            Path(str(self._settings.comparison)),
            Path(str(self._settings.splits)),
        )
        return tuple((str(path), path.stat().st_mtime) for path in paths if path.exists())

    def load_detection(self) -> Optional[dict]:
        """Return the detection report, or ``None`` when it is not on disk.

        The detection report holds the numbers the detector screen quotes:
        held-out mAP per class, and how the same checkpoint did on the water
        scenes and on clean frames.
        """
        path = Path(str(self._settings.detection_metrics))
        if not path.exists():
            return None
        import json

        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def load(self) -> ReportsBundle:
        """Return the parsed reports, cached until one of the files changes."""
        stamp = self._current_stamp()
        if self._cache is not None and stamp == self._stamp:
            return self._cache

        metrics_path = Path(str(self._settings.metrics))
        comparison_path = Path(str(self._settings.comparison))
        splits_path = Path(str(self._settings.splits))
        figures_dir = Path(str(self._settings.figures_dir))

        models = _read_metrics(metrics_path)
        comparison = _read_comparison(comparison_path, models)
        # splits.csv is generated per machine and is not committed; a fresh
        # clone still renders the results screen, just without the split table.
        dataset = _read_splits(splits_path) if splits_path.exists() else _empty_summary()
        best_model = comparison[0].name if comparison else next(iter(models), "")
        generated_at = metrics_path.stat().st_mtime

        import datetime

        bundle = ReportsBundle(
            models=models,
            comparison=comparison,
            dataset=dataset,
            best_model=best_model,
            figure_groups=_resolve_figures(figures_dir),
            confusion_tabs=_resolve_confusions(figures_dir),
            generated_at=datetime.datetime.fromtimestamp(generated_at).strftime("%Y-%m-%d %H:%M"),
        )
        self._cache, self._stamp = bundle, stamp
        return bundle
