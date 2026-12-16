#!/usr/bin/env python3
"""Turn the training and evaluation output into ``reports/detection_metrics.json``.

The dashboard's results screen reads one JSON file.  It is assembled here from
two sources that are written by other steps:

* ``runs/**/results.csv`` from ``scripts/train_detector.py`` — the per-epoch
  validation table, from which the best epoch is taken;
* ``reports/detection_eval.json`` from ``scripts/evaluate_detector.py`` — how
  the same checkpoint did on real photographs, positive and clean sets.

Usage
-----
    python scripts/write_detection_report.py \
        --results runs/detector/results.csv \
        --eval reports/detection_eval.json \
        --out reports/detection_metrics.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

CLASSES = ("plastic", "paper", "other")


def read_results(path: Path) -> Dict[str, object]:
    """Return the best epoch's row plus a training summary."""
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows:
        raise SystemExit(f"no rows in {path}")
    best = max(rows, key=lambda row: float(row.get("metrics/mAP50-95(B)", 0) or 0))
    per_class: Dict[str, Dict[str, float]] = {}
    for name in CLASSES:
        def value(prefix: str) -> float:
            key = f"{prefix}(B)"
            return float(best.get(key, 0) or 0)

        per_class[name] = {
            "precision": value("metrics/precision"),
            "recall": value("metrics/recall"),
            "map50": value("metrics/mAP50"),
            "map50_95": value("metrics/mAP50-95"),
        }
    return {
        "best_epoch": int(float(best.get("epoch", 0))) + 1,
        "epochs_run": len(rows),
        "seconds": round(sum(float(row.get("time", 0) or 0) for row in rows)),
        "overall": {
            "precision": float(best.get("metrics/precision(B)", 0) or 0),
            "recall": float(best.get("metrics/recall(B)", 0) or 0),
            "map50": float(best.get("metrics/mAP50(B)", 0) or 0),
            "map50_95": float(best.get("metrics/mAP50-95(B)", 0) or 0),
        },
        "per_class": per_class,
        "train_box_loss": float(best.get("train/box_loss", 0) or 0),
    }


def main() -> int:
    """Write the single report the results screen reads."""
    parser = argparse.ArgumentParser(description="Assemble the detection report")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/detection_metrics.json"))
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--train-images", type=int, default=0)
    parser.add_argument("--val-images", type=int, default=0)
    parser.add_argument("--backgrounds", type=int, default=0)
    parser.add_argument("--boxes", type=Path, default=None, help="data.yaml dataset; counts boxes per class")
    parser.add_argument("--val-model", type=Path, default=None, help="checkpoint to re-validate for per-class scores")
    parser.add_argument("--data", type=Path, default=None, help="dataset yaml used with --val-model")
    parser.add_argument("--note", action="append", default=[])
    args = parser.parse_args()

    training = read_results(args.results)
    class_boxes: Dict[str, int] = {}
    train_boxes = 0
    if args.boxes:
        labels: List[Path] = sorted((args.boxes / "train" / "labels").glob("*.txt"))
        for path in labels:
            for line in path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    class_boxes[parts[0]] = class_boxes.get(parts[0], 0) + 1
                    train_boxes += 1
        class_boxes = {name: class_boxes.get(str(index), 0) for index, name in enumerate(CLASSES)}

    # results.csv carries the overall metrics only; per-class numbers come from a
    # validation pass on the final checkpoint, which is what the boat reports.
    if args.val_model and args.data:
        from ultralytics import YOLO

        model = YOLO(str(args.val_model))
        validation = model.val(data=str(args.data), imgsz=args.image_size, device="cpu", verbose=False)
        per_class = {}
        for index, name in enumerate(CLASSES):
            precision, recall, map50, map50_95 = validation.box.class_result(index)
            per_class[name] = {"precision": precision, "recall": recall, "map50": map50, "map50_95": map50_95}
        training["per_class"] = per_class
        training["overall"] = {
            "precision": float(validation.box.mp),
            "recall": float(validation.box.mr),
            "map50": float(validation.box.map50),
            "map50_95": float(validation.box.map),
        }

    evaluation = json.loads(args.eval.read_text(encoding="utf-8")) if args.eval.exists() else {}
    report = {
        "checkpoint": "artifacts/detector_v2.pt",
        "image_size": args.image_size,
        "threshold": args.threshold,
        "heldout": {"precision": training["overall"]["precision"], "recall": training["overall"]["recall"],
                    "map50": training["overall"]["map50"], "map50_95": training["overall"]["map50_95"],
                    "per_class": training["per_class"], "best_epoch": training["best_epoch"],
                    "epochs_run": training["epochs_run"]},
        "real_photos": {"sets": evaluation.get("sets", {}), "threshold": evaluation.get("threshold")},
        "training": {
            "train_images": args.train_images,
            "val_images": args.val_images,
            "background_images": args.backgrounds,
            "train_boxes": train_boxes,
            "class_boxes": class_boxes,
            "epochs_run": training["epochs_run"],
            "minutes": round(training["seconds"] / 60.0, 1),
        },
        "notes": args.note,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    print(f"best epoch {training['best_epoch']} of {training['epochs_run']}: "
          f"mAP50 {training['overall']['map50']:.3f}, mAP50-95 {training['overall']['map50_95']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
