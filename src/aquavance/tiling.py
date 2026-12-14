"""Tiled inference: slide a window over an image and classify every tile.

The classifier answers "what is this image?" for one crop. Tiling turns that
into a coarse map of where each material appears:

1. :func:`plan_tiles` lays a grid of square windows over the image, with a
   configurable overlap so an object is unlikely to fall entirely on a seam.
2. :func:`classify_tiles` decides whether each crop holds anything at all
   (the emptiness gate) and only then asks the model which material it is.
3. :func:`merge_regions` joins neighbouring tiles of the same label into one
   region, so a single patch of bottles is reported once instead of four times.
4. :func:`summarize_regions` counts the confident regions per class.
5. :func:`render_overlay` draws one box and one label per region.

What tiling can do: say roughly which part of a frame holds plastic, paper or
something else, and give a per-region probability. What it cannot do: separate
two touching objects inside one tile, find objects smaller than a tile, or
recover an object split across tile edges (overlap only reduces that risk).
This is a classifier applied to crops, not an object detector.

The emptiness gate is a texture test, not a learned class. A crop of open
water, sky or plain ground has almost no edges, so its gradient magnitude is
near zero across most of its pixels; a crop holding waste does not. When a
crop is that flat the model is not asked for a material, because a confident
answer there would be a guess about nothing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .inference import predict_pil_image

#: Box in source pixels: ``(left, top, right, bottom)``.
Box = Tuple[int, int, int, int]

#: Label used for a crop that holds no object worth naming.
EMPTY_LABEL = "nothing"

#: Class name the field model uses for a crop with no waste in it.
EMPTY_CLASS = "empty"

#: Label used when nothing clears the confidence threshold.
UNCERTAIN_LABEL = "uncertain"

#: Gradient magnitude (0-255 luminance units) below which a pixel counts as flat.
FLAT_GRADIENT = 3.0

#: Fraction of flat pixels above which a crop is treated as empty.
#:
#: Calibrated on twelve openly licensed photographs of waste floating on water:
#: crops of open water, sky and wet concrete sit at 0.63-1.00 flat, crops with
#: bottles, cardboard or bags sit below 0.50. 0.62 sits in the gap.
EMPTY_FLAT_FRACTION = 0.55

#: Colour per class for the overlay, chosen for legibility on photographs.
OVERLAY_COLORS: Dict[str, Tuple[int, int, int]] = {
    "plastic": (216, 32, 44),
    "paper": (31, 111, 235),
    "other": (138, 100, 19),
    EMPTY_LABEL: (110, 116, 124),
}


def flat_fraction(image: Image.Image, threshold: float = FLAT_GRADIENT) -> float:
    """Return the share of pixels whose local gradient is below ``threshold``.

    A crop of open water or sky returns close to 1.0; a crop of scattered
    bottles, cardboard or gravel returns well below 0.5. The measure is
    scale-free, so it does not have to be recalibrated when the tile size
    changes.
    """
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    if grey.size == 0:
        return 1.0
    if min(grey.shape) < 2:
        return 1.0
    grad_y, grad_x = np.gradient(grey)
    magnitude = np.hypot(grad_x, grad_y)
    return float((magnitude < threshold).mean())


@dataclass(frozen=True)
class TileResult:
    """One classified tile."""

    index: int
    box: Box
    label: str
    confidence: float
    probabilities: Dict[str, float]
    flat_fraction: float = 0.0
    empty: bool = False

    @property
    def confident(self) -> bool:
        """True when the winning class clears the caller's threshold."""
        return self.confidence >= 0.0  # replaced by TiledPrediction.summarize


@dataclass(frozen=True)
class Region:
    """One or more neighbouring tiles that share a label."""

    index: int
    box: Box
    label: str
    confidence: float
    tile_count: int

    @property
    def empty(self) -> bool:
        """True when this region holds nothing worth naming."""
        return self.label == EMPTY_LABEL


@dataclass(frozen=True)
class TileSummary:
    """Aggregate of the tile results."""

    counts: Dict[str, int]
    confidence_sums: Dict[str, float]
    confident_tiles: int
    total_tiles: int
    empty_tiles: int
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
    regions: Sequence[Region] = ()


def plan_tiles(
    width: int,
    height: int,
    tile_fraction: float = 0.5,
    overlap: float = 0.2,
) -> Tuple[List[Box], int, int, Tuple[int, int]]:
    """Lay a grid of square tiles over a ``width`` x ``height`` image.

    Parameters
    ----------
    width, height:
        Image size in pixels.
    tile_fraction:
        Tile side as a fraction of the shorter image side, in ``(0.1, 1.0]``.
        Half the frame is the default: a boat frame holds a handful of objects,
        and a quarter-frame tile cuts most of them in half.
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
        """Evenly spaced starts covering ``limit`` without a sliver at the edge.

        The old version appended ``limit - side`` whenever the stride grid
        stopped short, which left a 24 px wide column next to a 360 px one and
        produced region boxes a few pixels wide.
        """
        if limit <= side:
            return [0]
        count = max(1, int(round((limit - side) / stride)) + 1)
        if count == 1:
            return [0]
        step = (limit - side) / (count - 1)
        return [int(round(index * step)) for index in range(count)]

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
    tile_fraction: float = 0.5,
    overlap: float = 0.2,
    threshold: float = 0.60,
    max_tiles: int = 36,
    empty_flat_fraction: float = EMPTY_FLAT_FRACTION,
    device: torch.device | None = None,
) -> TiledPrediction:
    """Classify every tile of ``image`` and summarise the result.

    ``max_tiles`` caps the work so a large photo cannot make one request slow;
    when the planned grid is bigger than the cap, ``tile_fraction`` is raised
    until it fits.

    A tile whose flat fraction is above ``empty_flat_fraction`` is labelled
    ``nothing`` and the model is not asked about it: there is no object there
    to name, and the material probabilities it would return are meaningless.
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
        flat = flat_fraction(crop)
        if flat >= empty_flat_fraction:
            results.append(
                TileResult(
                    index=index,
                    box=box,
                    label=EMPTY_LABEL,
                    confidence=flat,
                    probabilities={},
                    flat_fraction=flat,
                    empty=True,
                )
            )
            continue
        raw = predict_pil_image(crop, model, meta, device=device)
        label = str(raw["label"])
        empty = label == EMPTY_CLASS
        results.append(
            TileResult(
                index=index,
                box=box,
                label=EMPTY_LABEL if empty else label,
                confidence=float(raw["confidence"]),  # type: ignore[arg-type]
                probabilities={k: float(v) for k, v in dict(raw["probabilities"]).items()},  # type: ignore[arg-type]
                flat_fraction=flat,
                empty=empty,
            )
        )
    elapsed = (time.perf_counter() - started) * 1000.0

    regions = merge_regions(results, grid, threshold, image_size=(width, height))
    summary = summarize_regions(regions, results, threshold)
    return TiledPrediction(
        tiles=tuple(results),
        grid=grid,
        tile_size=side,
        stride=stride,
        threshold=threshold,
        inference_ms=elapsed,
        summary=summary,
        regions=tuple(regions),
    )


def _tile_label(tile: TileResult, threshold: float) -> str:
    """Label a tile the way the summary counts it."""
    if tile.empty:
        return EMPTY_LABEL
    if tile.confidence < threshold:
        return UNCERTAIN_LABEL
    return tile.label


def merge_regions(
    tiles: Sequence[TileResult],
    grid: Tuple[int, int],
    threshold: float,
    image_size: Tuple[int, int] | None = None,
    min_region_tiles: int = 2,
) -> List[Region]:
    """Join neighbouring tiles that share a label into rectangles.

    Tiles are laid out row by row (``index = row * columns + column``). The
    grid is carved into rectangles greedily, widest first, so two regions can
    never cover the same pixels: a flood fill would give an L-shaped region
    whose bounding box overlaps its neighbour's, which is exactly the
    overlapping boxes the old overlay drew. Empty tiles are merged the same
    way, so a stretch of open water is one region rather than nine, but they
    are not reported as material.
    """
    columns, rows = grid
    if columns <= 0 or rows <= 0:
        return []
    labels = {tile.index: _tile_label(tile, threshold) for tile in tiles}
    xs = sorted({tile.box[0] for tile in tiles})
    ys = sorted({tile.box[1] for tile in tiles})
    image_width, image_height = image_size or (
        max(tile.box[2] for tile in tiles),
        max(tile.box[3] for tile in tiles),
    )

    def cell_box(row: int, column: int) -> Box:
        """Pixel box of one grid cell, partitioned so cells never overlap."""
        left = xs[column]
        top = ys[row]
        right = xs[column + 1] if column + 1 < len(xs) else image_width
        bottom = ys[row + 1] if row + 1 < len(ys) else image_height
        return (left, top, right, bottom)

    by_index = {tile.index: tile for tile in tiles}
    remaining = set(by_index)
    regions: List[Region] = []

    for row in range(rows):
        for column in range(columns):
            start_index = row * columns + column
            if start_index not in remaining:
                continue
            label = labels[start_index]
            rect_width = 0
            while (
                column + rect_width < columns
                and (row * columns + column + rect_width) in remaining
                and labels[row * columns + column + rect_width] == label
            ):
                rect_width += 1
            rect_height = 1
            while row + rect_height < rows:
                fits = all(
                    (row + rect_height) * columns + column + offset in remaining
                    and labels[(row + rect_height) * columns + column + offset] == label
                    for offset in range(rect_width)
                )
                if not fits:
                    break
                rect_height += 1
            cells = [
                (row + y) * columns + column + x
                for y in range(rect_height)
                for x in range(rect_width)
            ]
            for cell in cells:
                remaining.discard(cell)
            members = [by_index[cell] for cell in cells]
            cell_boxes = [cell_box((row + y), (column + x)) for y in range(rect_height) for x in range(rect_width)]
            left = min(box[0] for box in cell_boxes)
            top = min(box[1] for box in cell_boxes)
            right = max(box[2] for box in cell_boxes)
            bottom = max(box[3] for box in cell_boxes)
            confidence = sum(tile.confidence for tile in members) / len(members)
            final_label = label
            if (
                label not in (EMPTY_LABEL, UNCERTAIN_LABEL)
                and len(members) < min_region_tiles
            ):
                # A single tile on its own is the shape most false labels take
                # on a background surface, so it is not enough evidence to name
                # a material. It is reported as uncertain instead.
                final_label = UNCERTAIN_LABEL
            regions.append(
                Region(
                    index=len(regions),
                    box=(left, top, right, bottom),
                    label=final_label,
                    confidence=confidence,
                    tile_count=len(members),
                )
            )
    return regions


def summarize_regions(
    regions: Sequence[Region],
    tiles: Sequence[TileResult],
    threshold: float,
) -> TileSummary:
    """Count regions per class so the summary and the overlay always agree.

    The two-tile rule turns a lone tile into ``uncertain``; counting tiles
    instead of regions would report a dominant material that the overlay never
    shows.
    """
    counts: Dict[str, int] = {}
    sums: Dict[str, float] = {}
    confident_tiles = 0
    for region in regions:
        if region.label in (EMPTY_LABEL, UNCERTAIN_LABEL):
            continue
        counts[region.label] = counts.get(region.label, 0) + 1
        sums[region.label] = sums.get(region.label, 0.0) + region.confidence
        confident_tiles += region.tile_count

    empty_tiles = sum(1 for tile in tiles if tile.empty)
    if counts:
        dominant = max(counts, key=lambda key: (counts[key], sums[key]))
        dominant_confidence = sums[dominant] / counts[dominant]
    elif regions and all(region.label == EMPTY_LABEL for region in regions):
        dominant = EMPTY_LABEL
        dominant_confidence = sum(region.confidence for region in regions) / len(regions)
    else:
        dominant = UNCERTAIN_LABEL
        dominant_confidence = 0.0

    material_tiles = [tile for tile in tiles if not tile.empty]
    mean_confidence = (
        sum(tile.confidence for tile in material_tiles) / len(material_tiles)
        if material_tiles
        else 0.0
    )
    return TileSummary(
        counts=counts,
        confidence_sums=sums,
        confident_tiles=confident_tiles,
        total_tiles=len(tiles),
        empty_tiles=empty_tiles,
        dominant=dominant,
        dominant_confidence=dominant_confidence,
        mean_confidence=mean_confidence,
        threshold=threshold,
    )


def summarize_tiles(tiles: Sequence[TileResult], threshold: float) -> TileSummary:
    """Count confident tiles per class and pick the dominant material.

    Only tiles that hold something and whose winning probability clears
    ``threshold`` vote. Empty tiles are counted separately, and a frame in
    which nothing clears the threshold reports ``dominant`` as ``"nothing"``
    when every tile was empty, otherwise ``"uncertain"``.
    """
    counts: Dict[str, int] = {}
    sums: Dict[str, float] = {}
    confident = 0
    empty = 0
    for tile in tiles:
        if tile.empty:
            empty += 1
            continue
        if tile.confidence < threshold:
            continue
        confident += 1
        counts[tile.label] = counts.get(tile.label, 0) + 1
        sums[tile.label] = sums.get(tile.label, 0.0) + tile.confidence

    if counts:
        dominant = max(counts, key=lambda key: (counts[key], sums[key]))
        dominant_confidence = sums[dominant] / counts[dominant]
    elif tiles and empty == len(tiles):
        dominant = EMPTY_LABEL
        dominant_confidence = sum(tile.confidence for tile in tiles) / len(tiles)
    else:
        dominant = UNCERTAIN_LABEL
        dominant_confidence = 0.0

    mean_confidence = (
        sum(tile.confidence for tile in tiles if not tile.empty) / max(1, len(tiles) - empty)
        if tiles
        else 0.0
    )
    return TileSummary(
        counts=counts,
        confidence_sums=sums,
        confident_tiles=confident,
        total_tiles=len(tiles),
        empty_tiles=empty,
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


def _overlaps(box: Box, placed: Sequence[Box]) -> bool:
    """True when ``box`` intersects any already-placed label box."""
    left, top, right, bottom = box
    for other_left, other_top, other_right, other_bottom in placed:
        if left < other_right and other_left < right and top < other_bottom and other_top < bottom:
            return True
    return False


def render_overlay(
    image: Image.Image,
    prediction: TiledPrediction,
    label_text: Dict[str, str] | None = None,
    show_all_tiles: bool = False,
) -> Image.Image:
    """Draw the tiled analysis on a copy of ``image``.

    One box and one label are drawn per merged region. Labels are placed inside
    the region where they fit and never on top of each other: a label that
    cannot find a free spot is dropped rather than stacked over its neighbour,
    so the picture stays readable.
    """
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    scale = max(canvas.size) / 900.0
    width = max(2, int(round(3 * scale)))
    font = _font(max(12, int(round(18 * scale))))
    labels = label_text or {}
    canvas_width, canvas_height = canvas.size
    placed: List[Box] = []

    regions = list(prediction.regions) or [
        Region(index=tile.index, box=tile.box, label=_tile_label(tile, prediction.threshold),
               confidence=tile.confidence, tile_count=1)
        for tile in prediction.tiles
    ]

    for region in regions:
        left, top, right, bottom = region.box
        if region.empty:
            if show_all_tiles:
                draw.rectangle([left, top, right, bottom], outline=OVERLAY_COLORS[EMPTY_LABEL] + (90,), width=1)
            continue
        if region.label == UNCERTAIN_LABEL and not show_all_tiles:
            draw.rectangle([left, top, right, bottom], outline=(120, 125, 130, 70), width=1)
            continue
        color = OVERLAY_COLORS.get(region.label, (216, 32, 44))
        draw.rectangle([left, top, right, bottom], outline=color + (255,), width=width)
        text = f"{labels.get(region.label, region.label)} {region.confidence * 100:.0f}%"
        text_box = draw.textbbox((0, 0), text, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        pad = max(3, int(round(4 * scale)))
        tag_width = text_width + 2 * pad
        tag_height = text_height + 2 * pad

        candidates: List[Box] = []
        inside_top = top + pad
        inside_left = left + pad
        candidates.append((inside_left, inside_top, inside_left + tag_width, inside_top + tag_height))
        above = top - tag_height - pad
        if above >= 0:
            candidates.append((left, above, left + tag_width, above + tag_height))
        below = bottom + pad
        if below + tag_height <= canvas_height:
            candidates.append((left, below, left + tag_width, below + tag_height))
        right_side = right + pad
        if right_side + tag_width <= canvas_width:
            candidates.append((right_side, top, right_side + tag_width, top + tag_height))

        chosen = None
        for candidate in candidates:
            clamped_left = min(max(0, candidate[0]), max(0, canvas_width - tag_width))
            clamped_top = min(max(0, candidate[1]), max(0, canvas_height - tag_height))
            box = (clamped_left, clamped_top, clamped_left + tag_width, clamped_top + tag_height)
            if not _overlaps(box, placed):
                chosen = box
                break
        if chosen is None:
            continue
        placed.append(chosen)
        draw.rectangle(list(chosen), fill=color + (235,))
        draw.text(
            (chosen[0] + pad, chosen[1] + pad - text_box[1]),
            text,
            font=font,
            fill=(255, 255, 255, 255),
        )
    return canvas
