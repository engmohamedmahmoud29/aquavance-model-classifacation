"""Tiled inference: slide a window over an image and classify every tile.

The classifier answers "what is this image?" for one crop. Tiling turns that
into a coarse map of where each material appears:

1. :func:`plan_tiles` lays a grid of square windows over the image, with a
   configurable overlap so an object is unlikely to fall entirely on a seam.
2. :func:`classify_tiles` runs the existing single-image model on each crop.
3. :func:`summarize_tiles` counts the confident tiles per class.
4. :func:`render_overlay` draws a box and a label on every confident tile.

What tiling can do: say roughly which part of a frame holds plastic, paper or
something else, and give a per-region probability. What it cannot do: separate
two touching objects inside one tile, find objects smaller than a tile, or
recover an object split across tile edges (overlap only reduces that risk).
This is a classifier applied to crops, not an object detector.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont

from .inference import predict_pil_image

#: Box in source pixels: ``(left, top, right, bottom)``.
Box = Tuple[int, int, int, int]

#: Colour per class for the overlay, chosen for legibility on photographs.
OVERLAY_COLORS: Dict[str, Tuple[int, int, int]] = {
    "plastic": (216, 32, 44),
    "paper": (31, 111, 235),
    "other": (138, 100, 19),
}


@dataclass(frozen=True)
class TileResult:
    """One classified tile."""

    index: int
    box: Box
    label: str
    confidence: float
    probabilities: Dict[str, float]

    @property
    def confident(self) -> bool:
        """True when the winning class clears the caller's threshold."""
        return self.confidence >= 0.0  # replaced by TiledPrediction.summarize


@dataclass(frozen=True)
class TileSummary:
    """Aggregate of the tile results."""

    counts: Dict[str, int]
    confidence_sums: Dict[str, float]
    confident_tiles: int
    total_tiles: int
    dominant: str
    dominant_confidence: float
    mean_confidence: float
    threshold: float


@dataclass(frozen=True)
class TiledPrediction:
    """Result of a tiled analysis."""

    tiles: Sequence[TileResult]
    grid: Tuple[int, int]
    tile_size: int
    stride: int
    threshold: float
    inference_ms: float
    summary: TileSummary


def plan_tiles(
    width: int,
    height: int,
    tile_fraction: float = 0.34,
    overlap: float = 0.25,
) -> Tuple[List[Box], int, int, Tuple[int, int]]:
    """Lay a grid of square tiles over a ``width`` x ``height`` image.

    Parameters
    ----------
    width, height:
        Image size in pixels.
    tile_fraction:
        Tile side as a fraction of the shorter image side, in ``(0.1, 1.0]``.
    overlap:
        Fraction of the tile side that consecutive tiles share, in ``[0, 0.9)``.

    Returns
    -------
    tuple
        ``(boxes, tile_size, stride, (columns, rows))``.
    """
    if width < 8 or height < 8:
        raise ValueError("image is too small to tile")
    tile_fraction = min(max(tile_fraction, 0.1), 1.0)
    overlap = min(max(overlap, 0.0), 0.9)

    side = int(round(min(width, height) * tile_fraction))
    side = max(16, min(side, min(width, height)))
    stride = max(8, int(round(side * (1.0 - overlap))))

    def starts(limit: int) -> List[int]:
        positions = list(range(0, max(limit - side, 0) + 1, stride))
        if not positions:
            positions = [0]
        if positions[-1] + side < limit:
            positions.append(limit - side)
        return positions

    xs = starts(width)
    ys = starts(height)
    boxes = [
        (x, y, x + side, y + side)
        for y in ys
        for x in xs
    ]
    return boxes, side, stride, (len(xs), len(ys))


@torch.no_grad()
def classify_tiles(
    image: Image.Image,
    model: torch.nn.Module,
    meta: Dict[str, object],
    tile_fraction: float = 0.34,
    overlap: float = 0.25,
    threshold: float = 0.60,
    max_tiles: int = 36,
    device: torch.device | None = None,
) -> TiledPrediction:
    """Classify every tile of ``image`` and summarise the result.

    ``max_tiles`` caps the work so a large photo cannot make one request slow;
    when the planned grid is bigger than the cap, ``tile_fraction`` is raised
    until it fits.
    """
    rgb = image.convert("RGB")
    width, height = rgb.size
    boxes, side, stride, grid = plan_tiles(width, height, tile_fraction, overlap)

    while len(boxes) > max_tiles and tile_fraction < 1.0:
        tile_fraction = min(1.0, tile_fraction + 0.08)
        boxes, side, stride, grid = plan_tiles(width, height, tile_fraction, overlap)

    started = time.perf_counter()
    results: List[TileResult] = []
    for index, box in enumerate(boxes):
        crop = rgb.crop(box)
        raw = predict_pil_image(crop, model, meta, device=device)
        results.append(
            TileResult(
                index=index,
                box=box,
                label=str(raw["label"]),
                confidence=float(raw["confidence"]),  # type: ignore[arg-type]
                probabilities={k: float(v) for k, v in dict(raw["probabilities"]).items()},  # type: ignore[arg-type]
            )
        )
    elapsed = (time.perf_counter() - started) * 1000.0

    summary = summarize_tiles(results, threshold)
    return TiledPrediction(
        tiles=tuple(results),
        grid=grid,
        tile_size=side,
        stride=stride,
        threshold=threshold,
        inference_ms=elapsed,
        summary=summary,
    )


def summarize_tiles(tiles: Sequence[TileResult], threshold: float) -> TileSummary:
    """Count confident tiles per class and pick the dominant material.

    Only tiles whose winning probability clears ``threshold`` vote. A frame in
    which nothing clears the threshold reports ``dominant`` as ``"uncertain"``
    instead of guessing.
    """
    counts: Dict[str, int] = {}
    sums: Dict[str, float] = {}
    confident = 0
    for tile in tiles:
        if tile.confidence < threshold:
            continue
        confident += 1
        counts[tile.label] = counts.get(tile.label, 0) + 1
        sums[tile.label] = sums.get(tile.label, 0.0) + tile.confidence

    if counts:
        dominant = max(counts, key=lambda key: (counts[key], sums[key]))
        dominant_confidence = sums[dominant] / counts[dominant]
    else:
        dominant = "uncertain"
        dominant_confidence = 0.0

    mean_confidence = (
        sum(tile.confidence for tile in tiles) / len(tiles) if tiles else 0.0
    )
    return TileSummary(
        counts=counts,
        confidence_sums=sums,
        confident_tiles=confident,
        total_tiles=len(tiles),
        dominant=dominant,
        dominant_confidence=dominant_confidence,
        mean_confidence=mean_confidence,
        threshold=threshold,
    )


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a bundled/system font at ``size``, falling back to the default."""
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_overlay(
    image: Image.Image,
    prediction: TiledPrediction,
    label_text: Dict[str, str] | None = None,
    show_all_tiles: bool = False,
) -> Image.Image:
    """Draw the tiled analysis on a copy of ``image``.

    Confident tiles get a coloured box and a label with their probability;
    every other tile gets a thin grey outline so the grid is visible without
    implying a detection.
    """
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    scale = max(canvas.size) / 900.0
    width = max(2, int(round(3 * scale)))
    font = _font(max(12, int(round(18 * scale))))
    labels = label_text or {}

    for tile in prediction.tiles:
        left, top, right, bottom = tile.box
        confident = tile.confidence >= prediction.threshold
        if not confident and not show_all_tiles:
            draw.rectangle([left, top, right, bottom], outline=(120, 125, 130, 70), width=1)
            continue
        color = OVERLAY_COLORS.get(tile.label, (216, 32, 44))
        if confident:
            draw.rectangle([left, top, right, bottom], outline=color + (255,), width=width)
            text = f"{labels.get(tile.label, tile.label)} {tile.confidence * 100:.0f}%"
            text_box = draw.textbbox((0, 0), text, font=font)
            text_width = text_box[2] - text_box[0]
            text_height = text_box[3] - text_box[1]
            pad = max(3, int(round(4 * scale)))
            tag_top = max(0, top - text_height - 2 * pad)
            draw.rectangle(
                [left, tag_top, left + text_width + 2 * pad, tag_top + text_height + 2 * pad],
                fill=color + (235,),
            )
            draw.text((left + pad, tag_top + pad - text_box[1]), text, font=font, fill=(255, 255, 255, 255))
        else:
            draw.rectangle([left, top, right, bottom], outline=(150, 150, 150, 120), width=1)
    return canvas
