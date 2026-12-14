"""Typed request/response models for the JSON API."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    """Probability of one class for the classified image or tile."""

    key: str = Field(description="Class key as used by the model, e.g. 'plastic'.")
    label: str = Field(description="Display name of the class.")
    probability: float = Field(ge=0.0, le=1.0, description="Softmax probability.")
    is_top: bool = Field(description="True for the winning class.")


class ModelInfo(BaseModel):
    """Which model produced the prediction."""

    name: str
    image_size: int
    num_classes: int


class ImageInfo(BaseModel):
    """Facts about the classified image."""

    filename: str
    width: int
    height: int
    thumbnail: Optional[str] = Field(
        default=None,
        description="Base64 JPEG data URL, or null when no preview was requested.",
    )


class PredictionResponse(BaseModel):
    """What ``POST /api/predict`` returns."""

    label: str
    label_display: str
    confidence: float
    confidence_level: str
    confidence_label: str
    scores: List[ClassProbability]
    inference_ms: float
    model: ModelInfo
    image: ImageInfo


class ErrorResponse(BaseModel):
    """A rejected request."""

    detail: str
