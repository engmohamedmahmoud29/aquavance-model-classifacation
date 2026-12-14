"""Every figure the notebook produces, in one place.

Figures are saved as PNG (150 dpi) so they can be dropped straight into the
graduation-project report.  Titles and axis labels stay in English: Arabic text
shaping in matplotlib needs extra font work, while the notebook markdown around
each figure is Arabic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms

from .engine import History

COLORS = ["#2E86AB", "#E0A458", "#6A994E", "#BC4B51", "#8D99AE"]
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def _save(figure: plt.Figure, path: Optional[str | Path]) -> plt.Figure:
    """Save ``figure`` when a path is given and return it."""
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, bbox_inches="tight", facecolor="white")
    return figure


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------
def plot_class_distribution(
    frame: pd.DataFrame,
    class_names: Sequence[str],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Target-class counts and how the original dataset classes fold into them."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    counts = frame["class_name"].value_counts().reindex(list(class_names), fill_value=0)
    bars = axes[0].bar(counts.index, counts.values, color=COLORS[: len(counts)])
    axes[0].bar_label(bars, fmt="%d", padding=2)
    axes[0].set_title("Target classes (what the model predicts)")
    axes[0].set_ylabel("images")
    axes[0].set_xlabel("class")

    pivot = (
        frame.pivot_table(index="source_class", columns="class_name", values="path", aggfunc="count")
        .reindex(columns=list(class_names))
        .fillna(0)
    )
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]
    bottom = np.zeros(len(pivot))
    for position, class_name in enumerate(class_names):
        values = pivot[class_name].to_numpy()
        axes[1].bar(pivot.index, values, bottom=bottom, label=class_name, color=COLORS[position])
        bottom += values
    axes[1].set_title("Original dataset classes and their target class")
    axes[1].set_ylabel("images")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend(frameon=False, fontsize=8)

    figure.tight_layout()
    return _save(figure, save_path)


def plot_sample_grid(
    frame: pd.DataFrame,
    class_names: Sequence[str],
    save_path: Optional[str | Path] = None,
    per_class: int = 4,
    seed: int = 0,
) -> plt.Figure:
    """One row per class with random training images."""
    rng = np.random.default_rng(seed)
    figure, axes = plt.subplots(len(class_names), per_class, figsize=(2.4 * per_class, 2.7 * len(class_names)))
    axes = np.atleast_2d(axes)

    for row, class_name in enumerate(class_names):
        subset = frame[frame["class_name"] == class_name]
        if subset.empty:
            continue
        picks = rng.choice(subset.index.to_numpy(), size=min(per_class, len(subset)), replace=False)
        for column in range(per_class):
            axis = axes[row, column]
            axis.axis("off")
            if column >= len(picks):
                continue
            with Image.open(subset.loc[picks[column], "cache_path"]) as image:
                axis.imshow(image.convert("RGB"))
            if column == 0:
                axis.set_title(class_name, loc="left", fontsize=11, fontweight="bold")
    figure.suptitle("Sample images per class (cached, resized)", y=1.01)
    figure.tight_layout()
    return _save(figure, save_path)


def plot_image_statistics(stats: pd.DataFrame, save_path: Optional[str | Path] = None) -> plt.Figure:
    """Size and brightness/contrast distribution of the images."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.8))

    axes[0].hist(stats["brightness"], bins=30, color=COLORS[0], alpha=0.9)
    axes[0].set_title("Brightness distribution (mean grey level)")
    axes[0].set_xlabel("brightness (0-255)")
    axes[0].set_ylabel("images")

    sizes = stats.groupby(["width", "height"]).size().reset_index(name="count")
    axes[1].scatter(sizes["width"], sizes["height"], s=sizes["count"] / sizes["count"].max() * 300, color=COLORS[1])
    for row in sizes.itertuples(index=False):
        axes[1].annotate(f"{row.width}x{row.height}", (row.width, row.height), fontsize=8, ha="center", va="bottom")
    axes[1].set_title("Original image sizes")
    axes[1].set_xlabel("width (px)")
    axes[1].set_ylabel("height (px)")

    figure.tight_layout()
    return _save(figure, save_path)


def plot_augmentations(
    frame: pd.DataFrame,
    class_names: Sequence[str],
    image_size: int = 128,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
    save_path: Optional[str | Path] = None,
    variants: int = 5,
    seed: int = 3,
) -> plt.Figure:
    """Show the same training image under different random augmentations."""
    from .data import build_transforms

    train_transform = build_transforms(image_size, train=True, mean=mean, std=std)
    sample = frame.sample(n=1, random_state=seed).iloc[0]

    figure, axes = plt.subplots(1, variants, figsize=(2.3 * variants, 2.8))
    axes = np.atleast_1d(axes)
    with Image.open(sample["cache_path"]) as image:
        image = image.convert("RGB")
        for index, axis in enumerate(axes):
            tensor = train_transform(image)
            array = tensor.permute(1, 2, 0).numpy()
            array = np.clip(array * np.array(std) + np.array(mean), 0, 1)
            axis.imshow(array)
            axis.axis("off")
            axis.set_title(f"augmentation {index + 1}", fontsize=9)
    figure.suptitle(f"Training augmentation applied to a '{sample['class_name']}' image", y=1.02)
    figure.tight_layout()
    return _save(figure, save_path)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def plot_training_curves(
    histories: Mapping[str, History],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Loss, validation accuracy and validation macro-F1 for every model."""
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))

    for index, (name, history) in enumerate(histories.items()):
        frame = history.frame()
        if frame.empty:
            continue
        color = COLORS[index % len(COLORS)]
        axes[0].plot(frame["epoch"], frame["train_loss"], marker="o", color=color, label=f"{name} train")
        axes[0].plot(frame["epoch"], frame["val_loss"], marker="s", linestyle="--", color=color, alpha=0.7, label=f"{name} val")
        axes[1].plot(frame["epoch"], frame["val_acc"], marker="o", color=color, label=name)
        axes[2].plot(frame["epoch"], frame["val_macro_f1"], marker="o", color=color, label=name)

    axes[0].set_title("Loss per epoch")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy")
    axes[1].set_title("Validation accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[2].set_title("Validation macro-F1")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("macro F1")
    for axis in axes:
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return _save(figure, save_path)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def plot_confusion_matrix(
    matrix: Sequence[Sequence[int]],
    class_names: Sequence[str],
    title: str = "Confusion matrix",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Row-normalised confusion matrix with raw counts in the cells."""
    matrix = np.asarray(matrix, dtype=float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalised = matrix / np.maximum(row_sums, 1)

    figure, axis = plt.subplots(figsize=(4.6, 4))
    image = axis.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(class_names)), class_names, rotation=20)
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set_xlabel("predicted")
    axis.set_ylabel("actual")
    axis.set_title(title)
    axis.grid(False)
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            value = int(matrix[row, column])
            share = normalised[row, column]
            axis.text(
                column,
                row,
                f"{value}\n{share:.0%}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if share > 0.55 else "black",
            )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="share of the row")
    figure.tight_layout()
    return _save(figure, save_path)


def plot_per_class_f1(
    metrics_by_model: Mapping[str, Mapping[str, object]],
    class_names: Sequence[str],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Grouped bar chart of per-class F1 for each model."""
    figure, axis = plt.subplots(figsize=(8, 4))
    width = 0.8 / max(1, len(metrics_by_model))

    for index, (name, metrics) in enumerate(metrics_by_model.items()):
        scores = [float(metrics["per_class"][name_]["f1"]) for name_ in class_names]  # type: ignore[index]
        positions = np.arange(len(class_names)) + index * width - 0.4 + width / 2
        bars = axis.bar(positions, scores, width=width, label=name, color=COLORS[index % len(COLORS)])
        axis.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)

    axis.set_xticks(np.arange(len(class_names)), class_names)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("F1 score")
    axis.set_title("Per-class F1 on the test set")
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return _save(figure, save_path)


def plot_model_comparison(
    table: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Accuracy and macro-F1 side by side for every model."""
    figure, axis = plt.subplots(figsize=(8, 4))
    positions = np.arange(len(table))
    width = 0.36
    first = axis.bar(positions - width / 2, table["accuracy"], width=width, label="accuracy", color=COLORS[0])
    second = axis.bar(positions + width / 2, table["macro_f1"], width=width, label="macro F1", color=COLORS[1])
    axis.bar_label(first, fmt="%.2f", fontsize=8)
    axis.bar_label(second, fmt="%.2f", fontsize=8)
    axis.set_xticks(positions, table["model"], rotation=12)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("score")
    axis.set_title("Test-set comparison")
    axis.legend(frameon=False)
    figure.tight_layout()
    return _save(figure, save_path)


def plot_predictions(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    class_names: Sequence[str],
    save_path: Optional[str | Path] = None,
    count: int = 8,
    seed: int = 0,
) -> plt.Figure:
    """Grid of test images with the predicted class and its probability."""
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(frame), size=min(count, len(frame)), replace=False)
    columns = min(4, len(picks))
    rows = int(np.ceil(len(picks) / columns))
    figure, axes = plt.subplots(
        rows, columns, figsize=(3.1 * columns, 3.7 * rows), gridspec_kw={"hspace": 0.28, "wspace": 0.06}
    )
    axes = np.atleast_1d(axes).ravel()

    for axis, position in zip(axes, picks):
        row = frame.iloc[position]
        with Image.open(row["cache_path"]) as image:
            axis.imshow(image.convert("RGB"))
        axis.axis("off")
        predicted = class_names[int(np.argmax(probabilities[position]))]
        confidence = float(np.max(probabilities[position]))
        truth = row["class_name"]
        axis.set_title(
            f"pred: {predicted} ({confidence:.0%})\nactual: {truth}",
            fontsize=9,
            pad=6,
            color="#2A7F62" if predicted == truth else "#B23A48",
        )
    for axis in axes[len(picks) :]:
        axis.axis("off")
    figure.suptitle("Example predictions on the test split", y=1.0)
    figure.tight_layout(h_pad=2.2)
    return _save(figure, save_path)
