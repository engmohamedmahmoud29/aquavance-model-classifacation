"""Training and evaluation loops with resumable checkpoints.

Every long-running stage writes three artefacts into ``artifacts/``:

``<stage>_history.json``  one record per finished epoch (losses, metrics, time)
``<stage>_last.pt``       weights after the last finished epoch (for resuming)
``<stage>_best.pt``       weights with the best validation macro-F1 (for testing)

Because each epoch is checkpointed, an interrupted run (closed laptop, killed
process, time limit) resumes exactly where it stopped instead of starting over.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

from .utils import format_seconds, load_json, save_json


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
@dataclass
class EpochRecord:
    """Metrics of a single finished epoch."""

    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    val_macro_f1: float
    lr: float
    seconds: float

    def as_dict(self) -> Dict[str, float]:
        """Return the record as a plain dict."""
        return dataclasses.asdict(self)


@dataclass
class History:
    """Epoch-by-epoch record of one training stage."""

    stage: str
    records: List[EpochRecord] = field(default_factory=list)
    total_seconds: float = 0.0
    resumed_from_epoch: int = 0

    @property
    def epochs(self) -> int:
        """Number of finished epochs."""
        return len(self.records)

    def add(self, record: EpochRecord) -> None:
        """Append one epoch record."""
        self.records.append(record)

    def frame(self) -> pd.DataFrame:
        """Return the history as a DataFrame (one row per epoch)."""
        if not self.records:
            return pd.DataFrame(
                columns=[
                    "epoch",
                    "train_loss",
                    "train_acc",
                    "val_loss",
                    "val_acc",
                    "val_macro_f1",
                    "lr",
                    "seconds",
                ]
            )
        return pd.DataFrame([r.as_dict() for r in self.records])

    def save(self, path: str | Path) -> None:
        """Persist the history as JSON."""
        payload = {
            "stage": self.stage,
            "total_seconds": self.total_seconds,
            "resumed_from_epoch": self.resumed_from_epoch,
            "records": [r.as_dict() for r in self.records],
        }
        save_json(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> "History":
        """Load a history written by :meth:`save`."""
        payload = load_json(path)
        return cls(
            stage=payload.get("stage", "unknown"),
            records=[EpochRecord(**record) for record in payload.get("records", [])],
            total_seconds=float(payload.get("total_seconds", 0.0)),
            resumed_from_epoch=int(payload.get("resumed_from_epoch", 0)),
        )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def combine_histories(*histories: History, stage: str = "combined") -> History:
    """Merge several stages into one continuous history (epochs renumbered).

    Useful when a model is trained in stages (frozen head, then fine-tuning)
    and the notebook wants a single set of curves for it.
    """
    combined = History(stage=stage)
    for history in histories:
        for record in history.records:
            combined.add(dataclasses.replace(record, epoch=combined.epochs + 1))
        combined.total_seconds += history.total_seconds
    return combined


def compute_metrics(
    y_true: Sequence[int],
    y_prob: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, object]:
    """Compute accuracy, macro scores, per-class scores and the confusion matrix.

    ``macro_f1`` is the headline number: it weights every class equally, which
    matters because ``other`` is the largest class in this dataset.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    # Clip only for the log-loss term, then renormalise so every row still
    # sums to one (otherwise sklearn warns and the loss is slightly wrong).
    clipped = np.clip(y_prob, 1e-7, 1.0)
    clipped /= clipped.sum(axis=1, keepdims=True)
    y_pred = y_prob.argmax(axis=1)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )

    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in class_names
    }

    # Top-2 accuracy: is the right answer at least the runner-up?
    top2 = float(np.mean([y_true[i] in np.argsort(-y_prob[i])[:2] for i in range(len(y_true))]))

    metrics: Dict[str, object] = {
        "support": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "top2_accuracy": top2,
        "log_loss": float(log_loss(y_true, clipped, labels=list(range(len(class_names))))),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(class_names)))
        ).tolist(),
        "class_names": list(class_names),
    }
    return metrics


def metrics_frame(
    results: Dict[str, Dict[str, object]],
    class_names: Sequence[str],
) -> pd.DataFrame:
    """Build the comparison table shown in the notebook.

    Parameters
    ----------
    results:
        ``{model name: {"metrics": {...}, "params": int, "train_seconds": float,
        "inference_ms": float}}``
    class_names:
        Class order, used to add one ``<class>_f1`` column per class.
    """
    rows = []
    for name, payload in results.items():
        metrics = payload["metrics"]
        row = {
            "model": name,
            "params": int(payload.get("params", 0)),
            "train_seconds": float(payload.get("train_seconds", 0.0)),
            "inference_ms_per_image": float(payload.get("inference_ms", float("nan"))),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "top2_accuracy": metrics["top2_accuracy"],
        }
        for class_name in class_names:
            row[f"{class_name}_f1"] = metrics["per_class"][class_name]["f1"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Loops
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    freeze_bn: bool = False,
) -> Tuple[float, float]:
    """Run one training epoch and return ``(mean loss, accuracy)``.

    ``freeze_bn`` keeps batch-norm layers in evaluation mode while the
    backbone is frozen, so the pretrained running statistics are not
    overwritten by 32-image batches.
    """
    model.train()
    if freeze_bn:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()

    running_loss = 0.0
    correct = 0
    total = 0
    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += float(loss.detach()) * targets.size(0)
        correct += int((logits.argmax(dim=1) == targets).sum())
        total += targets.size(0)
    return running_loss / max(1, total), correct / max(1, total)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
) -> Dict[str, np.ndarray]:
    """Return ``{"y_true", "y_prob", "loss"}`` for a whole loader."""
    model.eval()
    probabilities: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    total_loss = 0.0
    total = 0
    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        probabilities.append(probs.cpu().numpy())
        labels.append(targets.numpy())
        if criterion is not None:
            total_loss += float(criterion(logits, targets.to(device))) * targets.size(0)
            total += targets.size(0)
    return {
        "y_true": np.concatenate(labels) if labels else np.array([]),
        "y_prob": np.concatenate(probabilities) if probabilities else np.zeros((0, 1)),
        "loss": total_loss / max(1, total),
    }


def cosine_lr(base_lr: float, epoch: int, total_epochs: int, warmup: int = 0) -> float:
    """Cosine decay with an optional linear warm-up (epoch is 0-based)."""
    if warmup and epoch < warmup:
        return base_lr * (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, total_epochs - warmup)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(1.0, progress)))


def save_checkpoint(
    path: Path,
    model: nn.Module,
    epoch: int,
    meta: Dict[str, object],
    metrics: Optional[Dict[str, object]] = None,
) -> None:
    """Write model weights plus the metadata needed to rebuild the model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "meta": meta,
            "metrics": metrics or {},
        },
        path,
    )


def fit(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    *,
    stage: str,
    epochs: int,
    lr: float,
    device: torch.device,
    artifacts_dir: str | Path,
    meta: Dict[str, object],
    class_names: Sequence[str],
    weight_decay: float = 1e-4,
    class_weights: Optional[torch.Tensor] = None,
    patience: Optional[int] = None,
    freeze_bn: bool = False,
    resume: bool = True,
    log=print,
) -> Tuple[History, Dict[str, object]]:
    """Train ``model`` for ``epochs`` epochs, checkpointing every epoch.

    Returns the full :class:`History` and the metrics of the best epoch
    (selected on validation macro-F1).  The best weights are left loaded in
    ``model`` so the caller can evaluate straight away.
    """
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    history_path = artifacts / f"{stage}_history.json"
    last_path = artifacts / f"{stage}_last.pt"
    best_path = artifacts / f"{stage}_best.pt"
    best_metrics_path = artifacts / f"{stage}_best_metrics.json"

    history = History(stage=stage)
    if resume and history_path.exists():
        history = History.load(history_path)
        history.resumed_from_epoch = history.epochs

    if history.epochs >= epochs:
        log(f"[{stage}] already finished ({history.epochs} epochs) - loading best checkpoint")
        state = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        return history, load_json(best_metrics_path)

    if history.resumed_from_epoch and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        log(f"[{stage}] resuming from epoch {history.resumed_from_epoch}")

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None
    )

    best_score = -math.inf
    best_metrics: Dict[str, object] = {}
    if best_metrics_path.exists():
        best_metrics = load_json(best_metrics_path)
        best_score = float(best_metrics.get("macro_f1", -math.inf))
    epochs_without_improvement = 0

    for epoch in range(history.epochs, epochs):
        current_lr = cosine_lr(lr, epoch, epochs, warmup=0)
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        started = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, freeze_bn=freeze_bn
        )
        prediction = predict_loader(model, val_loader, device, criterion)
        metrics = compute_metrics(prediction["y_true"], prediction["y_prob"], class_names)
        elapsed = time.perf_counter() - started

        record = EpochRecord(
            epoch=epoch + 1,
            train_loss=train_loss,
            train_acc=train_acc,
            val_loss=float(prediction["loss"]),
            val_acc=float(metrics["accuracy"]),
            val_macro_f1=float(metrics["macro_f1"]),
            lr=current_lr,
            seconds=elapsed,
        )
        history.add(record)
        history.total_seconds += elapsed
        history.save(history_path)
        save_checkpoint(last_path, model, record.epoch, meta, metrics)

        improved = float(metrics["macro_f1"]) > best_score + 1e-6
        if improved:
            best_score = float(metrics["macro_f1"])
            best_metrics = metrics
            epochs_without_improvement = 0
            save_checkpoint(best_path, model, record.epoch, meta, metrics)
            save_json(metrics, best_metrics_path)
        else:
            epochs_without_improvement += 1

        log(
            f"[{stage}] epoch {record.epoch}/{epochs} "
            f"train_loss {train_loss:.4f} train_acc {train_acc:.3f} "
            f"val_loss {record.val_loss:.4f} val_acc {record.val_acc:.3f} "
            f"val_macroF1 {record.val_macro_f1:.3f} "
            f"({format_seconds(elapsed)})"
            + ("  *best*" if improved else "")
        )

        if patience is not None and epochs_without_improvement >= patience:
            log(f"[{stage}] early stopping after {record.epoch} epochs")
            break

    if best_path.exists():
        state = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"])
    return history, best_metrics


@torch.no_grad()
def measure_inference_speed(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_images: int = 128,
) -> float:
    """Return the average milliseconds per image at inference time."""
    model.eval()
    seen = 0
    started = time.perf_counter()
    for images, _, _ in loader:
        model(images.to(device))
        seen += images.size(0)
        if seen >= max_images:
            break
    if seen == 0:
        return float("nan")
    return (time.perf_counter() - started) / seen * 1000.0
