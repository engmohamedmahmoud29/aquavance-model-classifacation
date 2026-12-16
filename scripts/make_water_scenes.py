#!/usr/bin/env python3
"""Build synthetic water scenes by pasting labelled waste crops onto clean water.

The boxed training data is litter photographed on ground and beach.  The boat
sees the same materials floating on water, and a detector trained only on the
first does not transfer: on a water frame it emits one wide, low-confidence box
instead of pointing at the bottles.  Labelling river photographs by hand is
expensive and slow, so this script manufactures the missing combination: real
object pixels from the labelled corpus, placed on real water pixels, with exact
boxes because the paste position is known.

It is augmentation, not new data, and the README says so.  What it buys is
viewpoint variety and the water background the corpus does not have.

Usage
-----
    python scripts/make_water_scenes.py \
        --dataset data/detector \
        --backgrounds data/water/clean \
        --out data/detector/water \
        --scenes 1200
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFilter

CLASS_NAMES = ("plastic", "paper", "other")


def load_crops(dataset: Path, min_side: int = 24) -> List[Tuple[Image.Image, int]]:
    """Cut every labelled object out of the training split as a crop."""
    crops: List[Tuple[Image.Image, int]] = []
    for label_path in sorted((dataset / "train" / "labels").glob("*.txt")):
        image_path = next((dataset / "train" / "images").glob(label_path.stem + ".*"), None)
        if image_path is None:
            continue
        try:
            image = Image.open(image_path).convert("RGB")
        except OSError:
            continue
        width, height = image.size
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            class_index = int(parts[0])
            centre_x, centre_y, box_width, box_height = (float(value) for value in parts[1:5])
            left = max(0, int((centre_x - box_width / 2) * width))
            top = max(0, int((centre_y - box_height / 2) * height))
            right = min(width, int((centre_x + box_width / 2) * width))
            bottom = min(height, int((centre_y + box_height / 2) * height))
            if right - left < min_side or bottom - top < min_side:
                continue
            crops.append((image.crop((left, top, right, bottom)), class_index))
    return crops


def build_scene(background: Image.Image, crops: List[Tuple[Image.Image, int]], rng: random.Random) -> Tuple[Image.Image, List[str]]:
    """Place a handful of crops on one background and return the scene and labels."""
    scene = background.convert("RGB").copy()
    width, height = scene.size
    lines: List[str] = []
    for _ in range(rng.randint(1, 4)):
        crop, class_index = rng.choice(crops)
        scale = rng.uniform(0.08, 0.32) * width / max(crop.size)
        new_size = (max(16, int(crop.size[0] * scale)), max(16, int(crop.size[1] * scale)))
        piece = crop.resize(new_size, Image.Resampling.LANCZOS)
        if rng.random() < 0.5:
            piece = piece.rotate(rng.uniform(-18, 18), expand=True, resample=Image.Resampling.BICUBIC)
        if piece.size[0] >= width or piece.size[1] >= height:
            continue
        left = rng.randint(0, width - piece.size[0])
        top = rng.randint(0, height - piece.size[1])
        alpha = Image.new("L", piece.size, 255).filter(ImageFilter.GaussianBlur(1))
        scene.paste(piece, (left, top), alpha)
        centre_x = (left + piece.size[0] / 2) / width
        centre_y = (top + piece.size[1] / 2) / height
        lines.append(
            f"{class_index} {centre_x:.6f} {centre_y:.6f} {piece.size[0] / width:.6f} {piece.size[1] / height:.6f}"
        )
    return scene, lines


def main() -> int:
    """Write ``--scenes`` synthetic scenes with YOLO labels."""
    parser = argparse.ArgumentParser(description="Paste waste crops onto clean water")
    parser.add_argument("--dataset", type=Path, default=Path("data/detector"))
    parser.add_argument("--backgrounds", type=Path, default=Path("data/water/clean"))
    parser.add_argument("--out", type=Path, default=Path("data/detector/water"))
    parser.add_argument("--scenes", type=int, default=1200)
    parser.add_argument("--only-class", type=int, default=None, help="keep crops of one class only (0 plastic, 1 paper, 2 other)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    crops = load_crops(args.dataset)
    if args.only_class is not None:
        crops = [item for item in crops if item[1] == args.only_class]
    backgrounds = sorted(args.backgrounds.glob("*.jpg"))
    if not crops or not backgrounds:
        raise SystemExit("need both labelled crops and clean backgrounds")
    print(f"{len(crops)} crops from {len(backgrounds)} backgrounds")

    images = args.out / "images"
    labels = args.out / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    written = 0
    while written < args.scenes:
        background = Image.open(rng.choice(backgrounds)).convert("RGB")
        if min(background.size) < 320:
            background = background.resize((640, 640), Image.Resampling.LANCZOS)
        scene, lines = build_scene(background, crops, rng)
        if not lines:
            continue
        scene.save(images / f"water_{written:05d}.jpg", quality=90)
        (labels / f"water_{written:05d}.txt").write_text("\n".join(lines), encoding="utf-8")
        written += 1
    print(f"wrote {written} scenes to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
