#!/usr/bin/env python3
"""Train the object detector the dashboard serves.

Input is a COCO-format export of the waste dataset (``_annotations.coco.json``
plus images, the format Roboflow exports), plus a folder of background frames
that hold no waste.  The six source categories are folded into the three the
boat reports: plastic, paper (paper and cardboard) and other (glass, metal,
biodegradable).

Backgrounds matter as much as the positives.  A detector that has never seen a
clean frame of water learns that ripples and reflections are plastic, which is
exactly the failure the dashboard is meant to stop, so every clean frame is
added with an empty label file.

Usage
-----
    python scripts/train_detector.py \
        --coco-root data/garbage_coco \
        --backgrounds data/water/clean \
        --epochs 30 --imgsz 320 --batch 8

The script writes ``runs/detector/weights/best.pt``; copy it to
``artifacts/detector_v2.pt`` and re-run ``scripts/evaluate_detector.py``.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

#: Source category -> the three materials the boat reports.
CATEGORY_MAP: Dict[str, int] = {
    "plastic": 0,
    "paper": 1,
    "cardboard": 1,
    "glass": 2,
    "metal": 2,
    "biodegradable": 2,
}

CLASS_NAMES: Tuple[str, ...] = ("plastic", "paper", "other")


def collect(coco_root: Path, limit: int, seed: int) -> List[Tuple[Path, List[str], Tuple[int, ...]]]:
    """Read every COCO export under ``coco_root`` into YOLO label lines.

    Returns a list of ``(image_path, label_lines, classes_present)``.  Images
    holding paper or plastic are preferred when the pool is cut down to
    ``limit``, because those are the two classes the boat has to get right.
    """
    items: List[Tuple[Path, List[str], Tuple[int, ...]]] = []
    for annotation_file in glob.glob(str(coco_root / "**" / "_annotations.coco.json"), recursive=True):
        payload = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
        root = Path(annotation_file).parent
        categories = {entry["id"]: entry["name"] for entry in payload["categories"]}
        by_image: Dict[int, list] = collections.defaultdict(list)
        for annotation in payload["annotations"]:
            by_image[annotation["image_id"]].append(annotation)
        for image in payload["images"]:
            annotations = by_image.get(image["id"], [])
            if not annotations:
                continue
            width, height = image["width"], image["height"]
            lines: List[str] = []
            present = set()
            for annotation in annotations:
                left, top, box_width, box_height = annotation["bbox"]
                if box_width < 3 or box_height < 3:
                    continue
                name = categories[annotation["category_id"]]
                if name not in CATEGORY_MAP:
                    continue
                class_index = CATEGORY_MAP[name]
                centre_x = (left + box_width / 2) / width
                centre_y = (top + box_height / 2) / height
                lines.append(
                    f"{class_index} {centre_x:.6f} {centre_y:.6f} {box_width / width:.6f} {box_height / height:.6f}"
                )
                present.add(class_index)
            path = root / image["file_name"]
            if lines and path.exists():
                items.append((path, lines, tuple(sorted(present))))

    random.Random(seed).shuffle(items)
    priority = [item for item in items if 0 in item[2] or 1 in item[2]]
    rest = [item for item in items if not (0 in item[2] or 1 in item[2])]
    keep_priority = int(limit * 0.8)
    return priority[:keep_priority] + rest[: max(0, limit - keep_priority)]


def write_split(out: Path, split: str, items: List[Tuple[Path, List[str], Tuple[int, ...]]]) -> None:
    """Write one YOLO split: images/ plus labels/ with one txt per image."""
    image_dir = out / split / "images"
    label_dir = out / split / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for index, (path, lines, _) in enumerate(items):
        name = f"{split}_{index:05d}"
        shutil.copy(path, image_dir / f"{name}{path.suffix.lower()}")
        (label_dir / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")


def write_backgrounds(out: Path, folder: Path, crops_per_image: int, seed: int) -> int:
    """Add clean frames, and square crops of them, as label-free training images."""
    if not folder.exists():
        return 0
    rng = random.Random(seed)
    image_dir = out / "train" / "images"
    label_dir = out / "train" / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for path in sorted(folder.glob("*.jpg")):
        shutil.copy(path, image_dir / f"bg_{written:03d}.jpg")
        (label_dir / f"bg_{written:03d}.txt").write_text("", encoding="utf-8")
        written += 1
        image = Image.open(path).convert("RGB")
        width, height = image.size
        for _ in range(crops_per_image):
            side = rng.choice([192, 256, 320])
            if side > min(width, height):
                continue
            left = rng.randint(0, width - side)
            top = rng.randint(0, height - side)
            crop = image.crop((left, top, left + side, top + side)).resize((320, 320))
            crop.save(image_dir / f"bg_{written:03d}.jpg", quality=92)
            (label_dir / f"bg_{written:03d}.txt").write_text("", encoding="utf-8")
            written += 1
    return written


def main() -> int:
    """Build the YOLO dataset, then fine-tune YOLOv8n on it."""
    parser = argparse.ArgumentParser(description="Train the waste detector")
    parser.add_argument("--coco-root", type=Path, required=True, help="folder with COCO exports")
    parser.add_argument("--backgrounds", type=Path, default=Path("data/water/clean"), help="clean frames")
    parser.add_argument("--out", type=Path, default=Path("data/detector"), help="where the YOLO dataset is written")
    parser.add_argument("--limit", type=int, default=2400, help="training images after subsampling")
    parser.add_argument("--val", type=int, default=500, help="held-out images")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    items = collect(args.coco_root, args.limit + args.val, args.seed)
    train_items, val_items = items[: args.limit], items[args.limit : args.limit + args.val]
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    write_split(out, "train", train_items)
    write_split(out, "val", val_items)
    backgrounds = write_backgrounds(out, args.backgrounds, crops_per_image=7, seed=args.seed)
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train/images\nval: val/images\nnames:\n"
        + "".join(f"  {index}: {name}\n" for index, name in enumerate(CLASS_NAMES)),
        encoding="utf-8",
    )
    print(f"train images {len(train_items)} (+{backgrounds} backgrounds), val images {len(val_items)}")

    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(out / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",
        project="runs",
        name="detector",
        seed=args.seed,
        cos_lr=True,
        close_mosaic=4,
        plots=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
