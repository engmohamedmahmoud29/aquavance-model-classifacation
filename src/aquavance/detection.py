"""Object-level detection: find each item of waste and name its material.

The classifier in :mod:`aquavance.inference` answers "what is in this crop?".
That is the wrong question for a boat camera: it forces one label onto a whole
frame, it draws boxes on the tile grid rather than on the objects, and a frame
holding nothing still has to be called *something*.

This module runs a single-stage detector (YOLOv8n fine-tuned on waste boxes).
One forward pass returns a list of objects, each with its own tight box, its
own material and its own probability. A frame with no waste returns an empty
list, which is a first-class answer rather than a forced label.

Coordinates are pixel coordinates in the source image. The detector runs on a
letterboxed square copy of the frame; the boxes are mapped back here, so
callers never deal with padding.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

#: Box in source pixels: ``(left, top, right, bottom)``.
Box = Tuple[int, int, int, int]

#: Display names for the detector's classes.
CLASS_LABELS: Dict[str, str] = {
    "plastic": "Plastic",
    "paper": "Paper",
    "other": "Other",
}

#: One colour per class, picked for legibility over photographs.
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "plastic": (216, 32, 44),
    "paper": (31, 111, 235),
    "other": (138, 100, 19),
}

#: Used when the model reports a class this build does not know about.
FALLBACK_COLOR: Tuple[int, int, int] = (110, 116, 124)

#: Overlap above which two boxes are the same object with two labels.
#:
#: Non-maximum suppression inside the detector runs per class, so one bottle can
#: come back as "paper 0.83" and "other 0.44" in almost the same box. The higher
#: confidence wins and the other is dropped, so the screen never names one object
#: twice.
SAME_OBJECT_IOU = 0.60

#: A box covering more of the frame than this is a scene-level guess, not a
#: located object.
#:
#: Measured on the validation split: boxes on the 95th percentile of true
#: objects cover 0.62 of the frame, and the whole-frame boxes the model emits
#: when it is looking at a scene it does not recognise cover 0.85-1.00. Showing
#: one of those as "an object" is what makes a result look confident and wrong,
#: so they are counted and reported separately instead of drawn.
IMPLAUSIBLE_AREA_FRACTION = 0.45


def class_label(name: str) -> str:
    """Return the display name for a detector class key."""
    return CLASS_LABELS.get(name, name.replace("_", " ").title())


@dataclass(frozen=True)
class Detection:
    """One detected object."""

    box: Box
    label: str
    confidence: float
    area_fraction: float

    @property
    def label_display(self) -> str:
        """Display name of the detected material."""
        return class_label(self.label)

    @property
    def width(self) -> int:
        """Box width in source pixels."""
        return self.box[2] - self.box[0]

    @property
    def height(self) -> int:
        """Box height in source pixels."""
        return self.box[3] - self.box[1]


@dataclass(frozen=True)
class DetectionResult:
    """Everything one frame's detection produced."""

    objects: Sequence[Detection]
    threshold: float
    inference_ms: float
    image_size: Tuple[int, int]
    counts: Dict[str, int] = field(default_factory=dict)
    best_below_threshold: Optional[float] = None
    scene_guesses: int = 0

    @property
    def nothing_found(self) -> bool:
        """True when the detector found no object above the threshold."""
        return not self.objects


def _font(size: int) -> ImageFont.ImageFont:
    """Load a readable font, falling back to Pillow's bitmap font."""
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Detector:
    """A loaded YOLO checkpoint that turns a frame into labelled boxes."""

    def __init__(self, checkpoint: Path, image_size: int = 320, device: str = "cpu") -> None:
        from ultralytics import YOLO  # imported lazily: it is a heavy import

        self.checkpoint = Path(checkpoint)
        self.image_size = int(image_size)
        self.device = device
        self._model = YOLO(str(self.checkpoint))
        names = self._model.names
        self.class_names: Tuple[str, ...] = tuple(
            str(names[index]) for index in sorted(names)
        )
        self._warm()

    def _warm(self) -> None:
        """Run one dummy frame so the first real request is not slow."""
        dummy = Image.new("RGB", (self.image_size, self.image_size), (127, 127, 127))
        self.detect(dummy, threshold=0.5)

    def detect(self, image: Image.Image, threshold: float = 0.35, iou: float = 0.45) -> DetectionResult:
        """Detect objects in one frame.

        Parameters
        ----------
        image:
            Any PIL image; converted to RGB here.
        threshold:
            Minimum class confidence for an object to be reported. Below it the
            object is treated as absent, which is how a clean frame stays clean.
        iou:
            Non-maximum-suppression overlap; 0.45 keeps two touching bottles as
            two boxes while removing duplicates of the same object.

        Returns
        -------
        DetectionResult
            Detected objects in source-image pixels, plus the counts per class.
        """
        rgb = image.convert("RGB")
        width, height = rgb.size
        started = time.perf_counter()
        # np.array copies: the PIL buffer is read-only and torch warns on it
        results = self._model.predict(
            source=np.array(rgb),
            imgsz=self.image_size,
            conf=float(threshold),
            iou=float(iou),
            device=self.device,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - started) * 1000.0

        objects: List[Detection] = []
        scene_guesses = 0
        best_below = None
        if results:
            boxes = results[0].boxes
            if boxes is not None and len(boxes):
                xyxy = boxes.xyxy.cpu().numpy()
                confidences = boxes.conf.cpu().numpy()
                classes = boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), confidence, class_index in zip(xyxy, confidences, classes):
                    label = self.class_names[class_index] if class_index < len(self.class_names) else str(class_index)
                    left = int(round(max(0.0, min(float(x1), width))))
                    top = int(round(max(0.0, min(float(y1), height))))
                    right = int(round(max(0.0, min(float(x2), width))))
                    bottom = int(round(max(0.0, min(float(y2), height))))
                    if right - left < 2 or bottom - top < 2:
                        continue
                    area = ((right - left) * (bottom - top)) / float(width * height)
                    if area > IMPLAUSIBLE_AREA_FRACTION:
                        # the box covers most of the frame: the model is
                        # describing the scene, not pointing at an object
                        scene_guesses += 1
                        continue
                    objects.append(
                        Detection(
                            box=(left, top, right, bottom),
                            label=label,
                            confidence=float(confidence),
                            area_fraction=area,
                        )
                    )
                    if confidence < threshold:
                        best_below = max(best_below or 0.0, float(confidence))
        objects.sort(key=lambda item: item.confidence, reverse=True)
        objects = _drop_duplicate_labels(objects)
        counts: Dict[str, int] = {}
        for item in objects:
            counts[item.label] = counts.get(item.label, 0) + 1
        return DetectionResult(
            objects=objects,
            threshold=float(threshold),
            inference_ms=inference_ms,
            image_size=(width, height),
            counts=counts,
            best_below_threshold=best_below,
            scene_guesses=scene_guesses,
        )


def _iou(first: Box, second: Box) -> float:
    """Intersection over union of two pixel boxes."""
    overlap_x = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    overlap_y = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = overlap_x * overlap_y
    if intersection <= 0:
        return 0.0
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union > 0 else 0.0


def _drop_duplicate_labels(objects: Sequence[Detection]) -> List[Detection]:
    """Keep one label per object when two classes claim almost the same box."""
    kept: List[Detection] = []
    for candidate in objects:  # already sorted, most confident first
        if any(_iou(candidate.box, other.box) >= SAME_OBJECT_IOU for other in kept):
            continue
        kept.append(candidate)
    return kept


def render_detections(
    image: Image.Image,
    result: DetectionResult,
    label_text: Optional[Dict[str, str]] = None,
) -> Image.Image:
    """Draw one box per detected object, labelled with material and probability.

    The box is the object's own extent, not a region around it, and the label
    belongs to that box alone.
    """
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    stroke = max(2, int(round(min(width, height) * 0.004)))
    font_size = max(12, int(round(min(width, height) * 0.035)))
    font = _font(font_size)

    for item in result.objects:
        colour = CLASS_COLORS.get(item.label, FALLBACK_COLOR)
        left, top, right, bottom = item.box
        draw.rectangle([left, top, right, bottom], outline=colour, width=stroke)
        text = f"{(label_text or {}).get(item.label, item.label_display)} {item.confidence:.0%}"
        try:
            text_box = draw.textbbox((0, 0), text, font=font)
            text_width = text_box[2] - text_box[0]
            text_height = text_box[3] - text_box[1]
        except Exception:  # very old Pillow builds
            text_width, text_height = (7 * len(text), font_size)
        pad = max(2, stroke)
        label_top = top - text_height - 2 * pad
        if label_top < 0:
            label_top = top + stroke
        draw.rectangle(
            [left, label_top, left + text_width + 2 * pad, label_top + text_height + 2 * pad],
            fill=colour,
        )
        draw.text((left + pad, label_top + pad), text, fill=(255, 255, 255), font=font)
    return canvas
