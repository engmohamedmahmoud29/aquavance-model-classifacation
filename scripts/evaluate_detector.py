#!/usr/bin/env python3
"""Measure the detector on real photographs and write annotated output.

Two questions matter for the boat, and neither is answered by a single
accuracy figure:

1. On frames that hold waste, does it find the waste and call it the right
   material?
2. On frames that hold nothing, does it stay quiet?

So the script takes any number of named folders.  A folder whose name starts
with ``clean`` is treated as a negative set: every frame there should produce
no detection at all, and each frame that produces one is a false alarm.  Any
other folder is a positive set: the script reports how many frames produced at
least one detection and how many objects of each material were found.

Usage
-----
    python scripts/evaluate_detector.py \
        --checkpoint artifacts/detector_v2.pt \
        --set water_plastic=eval/water/plastic \
        --set water_paper=eval/water/paper \
        --set clean_water=eval/water/clean \
        --annotated reports/detection_examples \
        --json reports/detection_metrics.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image

from aquavance.detection import Detector, render_detections


def evaluate_folder(detector: Detector, folder: Path, threshold: float, annotated_dir: Path, tag: str) -> Dict[str, object]:
    """Run the detector over every image in one folder."""
    images = sorted(
        path for path in folder.glob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    per_image: List[Dict[str, object]] = []
    counts: Counter = Counter()
    frames_with_detection = 0
    times: List[float] = []
    annotated_dir.mkdir(parents=True, exist_ok=True)

    for path in images:
        image = Image.open(path).convert("RGB")
        started = time.perf_counter()
        result = detector.detect(image, threshold=threshold)
        times.append((time.perf_counter() - started) * 1000.0)
        if result.objects:
            frames_with_detection += 1
        for item in result.objects:
            counts[item.label] += 1
        render_detections(image, result).save(annotated_dir / f"{tag}__{path.stem}.jpg", quality=88)
        per_image.append(
            {
                "image": path.name,
                "objects": [
                    {"label": item.label, "confidence": round(item.confidence, 3), "box": list(item.box)}
                    for item in result.objects
                ],
            }
        )

    return {
        "folder": str(folder),
        "images": len(images),
        "frames_with_detection": frames_with_detection,
        "objects_by_material": dict(counts),
        "mean_ms": round(sum(times) / len(times), 1) if times else None,
        "per_image": per_image,
    }


def main() -> int:
    """Evaluate one checkpoint over named folders and write the report."""
    parser = argparse.ArgumentParser(description="Evaluate the waste detector")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="NAME=FOLDER", help="repeatable")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--annotated", type=Path, default=Path("reports/detection_examples"))
    parser.add_argument("--json", type=Path, default=Path("reports/detection_metrics.json"))
    args = parser.parse_args()

    torch.set_num_threads(2)
    detector = Detector(args.checkpoint, image_size=args.image_size)
    report: Dict[str, object] = {
        "checkpoint": str(args.checkpoint),
        "image_size": args.image_size,
        "threshold": args.threshold,
        "sets": {},
    }
    for entry in args.set:
        name, _, folder = entry.partition("=")
        summary = evaluate_folder(detector, Path(folder), args.threshold, args.annotated, name)
        report["sets"][name] = summary  # type: ignore[index]
        kind = "negative" if name.startswith("clean") else "positive"
        print(
            f"{name} ({kind}): {summary['images']} images, "
            f"{summary['frames_with_detection']} with a detection, objects {summary['objects_by_material']}"
        )
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
