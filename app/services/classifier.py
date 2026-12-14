"""Prediction service: one loaded checkpoint, thread-safe single-image inference.

The model is loaded once, lazily, and kept in memory for the lifetime of the
process.  Inference is serialised with a lock because a laptop CPU has nothing
to gain from two concurrent forward passes, and a single lock keeps latency
predictable for the live-camera screen.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from PIL import Image

from aquavance.inference import load_model, predict_pil_image
from aquavance.models import describe_model

from ..presentation import class_label, class_note, confidence_band, model_label
from ..settings import DashboardSettings


@dataclass(frozen=True)
class Prediction:
    """Result of classifying one frame."""

    label: str
    label_index: int
    confidence: float
    probabilities: Dict[str, float]
    inference_ms: float


class ClassifierService:
    """Owns the trained model and answers one-image-at-a-time predictions."""

    def __init__(self, settings: DashboardSettings) -> None:
        self._settings = settings
        self._model: Optional[torch.nn.Module] = None
        self._meta: Dict[str, object] = {}
        self._lock = threading.Lock()
        self._load_error: Optional[str] = None

    # -- lifecycle ---------------------------------------------------------
    @property
    def is_loaded(self) -> bool:
        """True once the checkpoint is in memory and warmed up."""
        return self._model is not None

    @property
    def load_error(self) -> Optional[str]:
        """Reason the checkpoint could not be loaded, if any."""
        return self._load_error

    def load(self) -> None:
        """Load the checkpoint and run one warm-up pass (idempotent)."""
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            checkpoint = Path(str(self._settings.checkpoint))
            if not checkpoint.exists():
                self._load_error = f"ملف الموديل مش موجود: {checkpoint}"
                raise FileNotFoundError(self._load_error)
            torch.set_num_threads(max(1, self._settings.inference_threads))
            model, meta = load_model(checkpoint, device=torch.device("cpu"))
            # Warm-up: the first forward pass allocates buffers and would
            # otherwise be several times slower than every later one.
            warmup = Image.new("RGB", (meta.get("image_size", 128), meta.get("image_size", 128)), (127, 127, 127))  # type: ignore[arg-type]
            predict_pil_image(warmup, model, meta, device=torch.device("cpu"))
            self._meta = meta
            self._model = model

    # -- metadata ----------------------------------------------------------
    def model_info(self) -> Dict[str, object]:
        """Return a description of the loaded model for the interface."""
        self.load()
        assert self._model is not None
        total, _ = describe_model(self._model)
        name = f"{self._meta.get('backbone', 'model')} ({self._meta.get('model_type', 'transfer')})"
        return {
            "name": name,
            "name_ar": model_label(str(self._meta.get("backbone", "model"))),
            "image_size": int(self._meta.get("image_size", 128)),  # type: ignore[arg-type]
            "num_classes": int(self._meta.get("num_classes", 3)),  # type: ignore[arg-type]
            "params": total,
            "checkpoint": str(self._settings.checkpoint),
            "epoch": self._meta.get("epoch"),
        }

    def class_names(self) -> Tuple[str, ...]:
        """Class order used by the model output."""
        self.load()
        return tuple(self._meta.get("class_names", ()))  # type: ignore[arg-type]

    # -- inference ---------------------------------------------------------
    def predict(self, image: Image.Image) -> Prediction:
        """Classify one decoded RGB image.

        Parameters
        ----------
        image:
            Any PIL image; it is converted to RGB here so callers do not have
            to think about palettes, CMYK JPEGs or alpha channels.

        Returns
        -------
        Prediction
            Winning class, its probability, every class probability and the
            wall-clock inference time in milliseconds.
        """
        self.load()
        assert self._model is not None
        rgb = image.convert("RGB")
        with self._lock:
            started = time.perf_counter()
            result = predict_pil_image(rgb, self._model, self._meta, device=torch.device("cpu"))
            inference_ms = (time.perf_counter() - started) * 1000.0
        return Prediction(
            label=str(result["label"]),
            label_index=int(result["label_index"]),  # type: ignore[arg-type]
            confidence=float(result["confidence"]),  # type: ignore[arg-type]
            probabilities={k: float(v) for k, v in dict(result["probabilities"]).items()},  # type: ignore[arg-type]
            inference_ms=inference_ms,
        )

    def describe_prediction(self, prediction: Prediction, filename: str, image: Image.Image, thumbnail: Optional[str]) -> Dict[str, object]:
        """Shape a :class:`Prediction` into the JSON contract of the API."""
        level, level_label = confidence_band(prediction.confidence)
        ordered = sorted(prediction.probabilities.items(), key=lambda item: item[1], reverse=True)
        info = self.model_info()
        return {
            "label": prediction.label,
            "label_ar": class_label(prediction.label),
            "label_note_ar": class_note(prediction.label),
            "confidence": prediction.confidence,
            "confidence_level": level,
            "confidence_label_ar": level_label,
            "scores": [
                {
                    "key": key,
                    "label_ar": class_label(key),
                    "probability": value,
                    "is_top": key == prediction.label,
                }
                for key, value in ordered
            ],
            "inference_ms": round(prediction.inference_ms, 2),
            "model": {
                "name": str(info["name"]),
                "name_ar": str(info["name_ar"]),
                "image_size": int(info["image_size"]),  # type: ignore[arg-type]
                "num_classes": int(info["num_classes"]),  # type: ignore[arg-type]
                "checkpoint": str(info["checkpoint"]),
            },
            "image": {
                "filename": filename,
                "width": image.width,
                "height": image.height,
                "thumbnail": thumbnail,
            },
        }
