#!/usr/bin/env python3
"""Fine-tune the transfer model on water-surface frames, with replay.

Why this script exists: the model is trained on landfill photographs and does
not transfer to waste floating on water (see ``data/water/README.md``). This is
the documented path to adapt it once water frames exist.

The recipe is deliberately conservative:

1. Start from ``artifacts/transfer_finetune_best.pt``.
2. Freeze the backbone except the last ``--blocks`` feature blocks and the head.
3. Train on ``--train-dir`` (``<class>/*.jpg`` water frames) **plus** a replay
   sample of the original landfill training split, so the model does not forget
   the classes it already knows.
4. Report plastic recall on the held-out water set and accuracy on the landfill
   test split before and after, so any gain is visible next to any forgetting.

Example
-------
    python scripts/finetune_water.py --train-dir data/water/train \\
        --eval-dir data/water/eval --epochs 4 --blocks 3

``--dry-run`` runs a single small epoch and prints the deltas without saving a
checkpoint; use it to check the wiring.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aquavance.config import load_config  # noqa: E402
from aquavance.inference import build_eval_transform, load_model, predict_pil_image  # noqa: E402
from aquavance.models import unfreeze_last_blocks  # noqa: E402
from aquavance.utils import get_device, set_seed  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class FolderDataset(Dataset):
    """Images from ``<root>/<class>/*.jpg`` with the model's class order."""

    def __init__(self, root: Path, class_names: Sequence[str], image_size: int) -> None:
        self.class_names = list(class_names)
        self.transform = build_eval_transform(image_size)
        self.samples: List[Tuple[Path, int]] = []
        for index, name in enumerate(self.class_names):
            folder = root / name
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in IMAGE_SUFFIXES:
                    self.samples.append((path, index))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, label


class ReplayDataset(Dataset):
    """A fixed random sample of the original training split (anti-forgetting)."""

    def __init__(self, samples: Sequence[Tuple[Path, int]], image_size: int) -> None:
        self.samples = list(samples)
        self.transform = build_eval_transform(image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, label


def read_split(split_path: Path, split: str, class_names: Sequence[str], limit: int, seed: int) -> List[Tuple[Path, int]]:
    """Rows of ``splits.csv`` for one split, capped at ``limit`` and shuffled."""
    import csv
    import random

    rows: List[Tuple[Path, int]] = []
    with open(split_path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != split:
                continue
            path = Path(row["cache_path"])
            if not path.exists():
                path = PROJECT_ROOT / "data" / "cache_192" / row["path"]
            if not path.exists():
                continue
            rows.append((path, class_names.index(row["class_name"])))
    random.Random(seed).shuffle(rows)
    return rows[:limit]


@torch.no_grad()
def evaluate(model, meta: Dict[str, object], loader: DataLoader) -> Tuple[float, Dict[int, int], int]:
    """Return ``(accuracy, correct per class, total)`` for ``loader``."""
    model.eval()
    correct = 0
    total = 0
    per_class: Dict[int, int] = {}
    for images, labels in loader:
        logits = model(images)
        predictions = logits.argmax(dim=1)
        correct += int((predictions == labels).sum())
        total += int(labels.numel())
        for label, prediction in zip(labels.tolist(), predictions.tolist()):
            if label == prediction:
                per_class[label] = per_class.get(label, 0) + 1
    return (correct / total if total else 0.0), per_class, total


def class_recall(per_class: Dict[int, int], dataset: Dataset, class_index: int) -> float:
    """Recall for one class inside a dataset."""
    support = sum(1 for _, label in dataset.samples if label == class_index)  # type: ignore[attr-defined]
    if not support:
        return float("nan")
    return per_class.get(class_index, 0) / support


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", default="data/water/train", help="water frames: <class>/*.jpg")
    parser.add_argument("--eval-dir", default="data/water/eval", help="held-out water frames")
    parser.add_argument("--replay", type=int, default=600, help="landfill training images to replay")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--blocks", type=int, default=3, help="backbone blocks to unfreeze")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--checkpoint", default="artifacts/transfer_finetune_best.pt")
    parser.add_argument("--output", default="artifacts/water_finetune_best.pt")
    parser.add_argument("--dry-run", action="store_true", help="one small epoch, no checkpoint written")
    args = parser.parse_args(argv)

    cfg = load_config()
    set_seed(cfg.train.seed)
    device = get_device()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    model, meta = load_model(PROJECT_ROOT / args.checkpoint, device=device)
    class_names = list(meta["class_names"])  # type: ignore[arg-type]
    image_size = int(meta["image_size"])  # type: ignore[arg-type]

    train_dir = PROJECT_ROOT / args.train_dir
    eval_dir = PROJECT_ROOT / args.eval_dir
    water_train = FolderDataset(train_dir, class_names, image_size)
    water_eval = FolderDataset(eval_dir, class_names, image_size)
    if not len(water_train) or not len(water_eval):
        print(f"No images found. Expected {train_dir}/<class>/ and {eval_dir}/<class>/ with {class_names}.")
        return 1

    replay_rows = read_split(PROJECT_ROOT / "artifacts" / "splits.csv", "train", class_names, args.replay, cfg.train.seed)
    replay = ReplayDataset(replay_rows, image_size)
    landfill_test = ReplayDataset(
        read_split(PROJECT_ROOT / "artifacts" / "splits.csv", "test", class_names, 10_000, cfg.train.seed),
        image_size,
    )
    print(f"water train {len(water_train)} · water eval {len(water_eval)} · replay {len(replay)} · landfill test {len(landfill_test)}")

    plastic_index = class_names.index("plastic")
    eval_loader = DataLoader(water_eval, batch_size=16, shuffle=False)
    landfill_loader = DataLoader(landfill_test, batch_size=32, shuffle=False)
    before_water, before_per_class, _ = evaluate(model, meta, eval_loader)
    before_landfill, _, _ = evaluate(model, meta, landfill_loader)
    print(f"before: water accuracy {before_water:.3f} · water plastic recall {class_recall(before_per_class, water_eval, plastic_index):.3f} · landfill accuracy {before_landfill:.3f}")

    unfrozen = unfreeze_last_blocks(model, args.blocks)
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=cfg.train.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    combined = torch.utils.data.ConcatDataset([water_train, replay])
    loader = DataLoader(combined, batch_size=args.batch_size, shuffle=True, drop_last=len(combined) > args.batch_size)
    epochs = 1 if args.dry_run else args.epochs
    steps_per_epoch = 2 if args.dry_run else None

    model.train()
    for epoch in range(epochs):
        running = 0.0
        for step, (images, labels) in enumerate(loader):
            images, labels = images.to(device), labels.to(device)
            optimiser.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimiser.step()
            running += float(loss.detach())
            if steps_per_epoch and step + 1 >= steps_per_epoch:
                break
        print(f"epoch {epoch + 1}/{epochs}: loss {running / (step + 1):.4f} · unfrozen blocks {unfrozen}")

    after_water, after_per_class, _ = evaluate(model, meta, eval_loader)
    after_landfill, _, _ = evaluate(model, meta, landfill_loader)
    print(f"after:  water accuracy {after_water:.3f} · water plastic recall {class_recall(after_per_class, water_eval, plastic_index):.3f} · landfill accuracy {after_landfill:.3f}")
    print(f"delta:  water {after_water - before_water:+.3f} · plastic recall {class_recall(after_per_class, water_eval, plastic_index) - class_recall(before_per_class, water_eval, plastic_index):+.3f} · landfill {after_landfill - before_landfill:+.3f}")

    if args.dry_run:
        print("dry run: no checkpoint written")
        return 0

    output = PROJECT_ROOT / args.output
    torch.save({"state_dict": model.state_dict(), "meta": meta, "epoch": epochs}, output)
    print(f"saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
