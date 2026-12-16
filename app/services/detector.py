"""Detection service: one loaded detector, one frame in, labelled boxes out.

The dashboard's job is to answer "what is in this frame, and where".  A
detector answers that directly: each object gets its own box, its own material
and its own probability, and a frame with no waste returns no objects instead
of the least-bad class.

Inference is serialised with a lock: a laptop CPU gains nothing from two
concurrent forward passes, and one lock keeps live-camera latency predictable.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Dict, Optional

import torch
from PIL import Image

from aquavance.detection import DetectionResult, Detector, class_label, render_detections

from ..settings import DashboardSettings


class DetectorService:
    """Owns the detection checkpoint and answers one frame at a time."""

    def __init__(self, settings: DashboardSettings) -> None:
        self._settings = settings
        self._detector: Optional[Detector] = None
        self._lock = threading.Lock()
        self._load_error: Optional[str] = None

    # -- lifecycle ---------------------------------------------------------
    @property
    def is_loaded(self) -> bool:
        """True once the checkpoint is in memory and warmed up."""
        return self._detector is not None

    @property
    def load_error(self) -> Optional[str]:
        """Reason the checkpoint could not be loaded, if any."""
        return self._load_error

    def load(self) -> None:
        """Load the checkpoint and run one warm-up pass (idempotent)."""
        if self._detector is not None:
            return
        with self._lock:
            if self._detector is not None:
                return
            checkpoint = Path(str(self._settings.detector_checkpoint))
            if not checkpoint.exists():
                self._load_error = f"Detector checkpoint not found: {checkpoint}"
                raise FileNotFoundError(self._load_error)
            torch.set_num_threads(max(1, self._settings.inference_threads))
            self._detector = Detector(
                checkpoint,
                image_size=int(self._settings.detect_image_size),
                device="cpu",
            )

    # -- metadata ----------------------------------------------------------
    def model_info(self) -> Dict[str, object]:
        """Return a description of the loaded detector for the interface."""
        self.load()
        assert self._detector is not None
        return {
            "name": Path(str(self._settings.detector_checkpoint)).stem,
            "image_size": self._detector.image_size,
            "classes": list(self._detector.class_names),
        }

    # -- inference ---------------------------------------------------------
    def detect(self, image: Image.Image, threshold: Optional[float] = None) -> DetectionResult:
        """Detect waste objects in one frame."""
        self.load()
        assert self._detector is not None
        limit = float(self._settings.detect_threshold if threshold is None else threshold)
        with self._lock:
            started = time.perf_counter()
            result = self._detector.detect(image.convert("RGB"), threshold=limit)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        return DetectionResult(
            objects=result.objects,
            threshold=result.threshold,
            inference_ms=elapsed_ms,
            image_size=result.image_size,
            counts=result.counts,
            best_below_threshold=result.best_below_threshold,
            scene_guesses=result.scene_guesses,
        )

    def annotate(self, image: Image.Image, result: DetectionResult) -> Image.Image:
        """Draw the detected objects on a copy of the frame."""
        return render_detections(image, result, label_text={name: class_label(name) for name in ("plastic", "paper", "other")})

    def describe(self, result: DetectionResult, filename: str, image: Image.Image, annotated: Optional[str]) -> Dict[str, object]:
        """Shape a detection result into the JSON/template contract."""
        objects = [
            {
                "index": index,
                "box": list(item.box),
                "label": item.label,
                "label_display": item.label_display,
                "confidence": item.confidence,
                "area_fraction": item.area_fraction,
                "width": item.width,
                "height": item.height,
            }
            for index, item in enumerate(result.objects)
        ]
        ordered = sorted(result.counts.items(), key=lambda pair: (-pair[1], pair[0]))
        return {
            "objects": objects,
            "nothing_found": result.nothing_found,
            "scene_guesses": result.scene_guesses,
            "threshold": result.threshold,
            "best_below_threshold": result.best_below_threshold,
            "counts": [
                {"key": key, "label": class_label(key), "objects": count}
                for key, count in ordered
            ],
            "total_objects": len(objects),
            "inference_ms": round(result.inference_ms, 2),
            "model": self.model_info(),
            "image": {
                "filename": filename,
                "width": image.width,
                "height": image.height,
            },
            "annotated": annotated,
        }
