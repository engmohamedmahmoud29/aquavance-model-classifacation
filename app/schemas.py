"""Typed request/response models for the JSON API.

The browser talks to ``POST /api/predict``; declaring the response here keeps
that contract explicit (and documented automatically at ``/api/docs``).
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    """Probability of one target class for the classified frame."""

    key: str = Field(description="Class key as used by the model, e.g. 'plastic'.")
    label_ar: str = Field(description="Arabic label shown in the interface.")
    probability: float = Field(ge=0.0, le=1.0, description="Softmax probability.")
    is_top: bool = Field(description="True for the winning class.")


class ModelInfo(BaseModel):
    """Which model produced the prediction."""

    name: str
    name_ar: str
    image_size: int
    num_classes: int
    checkpoint: str


class ImageInfo(BaseModel):
    """Facts about the classified frame."""

    filename: str
    width: int
    height: int
    thumbnail: Optional[str] = Field(
        default=None,
        description="Base64 JPEG data URL, or null when the caller asked for no preview.",
    )


class PredictionResponse(BaseModel):
    """What ``POST /api/predict`` returns."""

    label: str
    label_ar: str
    label_note_ar: str
    confidence: float
    confidence_level: str
    confidence_label_ar: str
    scores: List[ClassProbability]
    inference_ms: float
    model: ModelInfo
    image: ImageInfo


class ErrorResponse(BaseModel):
    """A rejected request, with an Arabic message ready to display."""

    detail: str
