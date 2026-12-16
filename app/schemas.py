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
    """What ``POST /api/detect`` returns."""

    label: str
    label_display: str
    confidence: float
    confidence_level: str
    confidence_label: str
    scores: List[ClassProbability]
    inference_ms: float
    model: ModelInfo
    image: ImageInfo


class DetectedObject(BaseModel):
    """One detected object: its own box, its own material, its own probability."""

    index: int
    box: List[int] = Field(description="[left, top, right, bottom] in source pixels.")
    label: str = Field(description="Detector class key, e.g. 'plastic'.")
    label_display: str = Field(description="Display name of the material.")
    confidence: float = Field(ge=0.0, le=1.0, description="Model confidence for this object.")
    area_fraction: float = Field(ge=0.0, le=1.0, description="Box area as a share of the frame.")
    width: int
    height: int


class DetectedCount(BaseModel):
    """How many objects of one material were found."""

    key: str
    label: str
    objects: int


class DetectionImageInfo(BaseModel):
    """Facts about the analysed frame."""

    filename: str
    width: int
    height: int
    thumbnail: Optional[str] = Field(
        default=None,
        description="Base64 JPEG data URL, or null when no preview was requested.",
    )


class DetectionResponse(BaseModel):
    """What ``POST /api/detect`` returns."""

    objects: List[DetectedObject]
    nothing_found: bool = Field(description="True when no object cleared the confidence threshold.")
    scene_guesses: int = Field(
        default=0,
        description="Boxes that covered most of the frame and were therefore not reported as objects.",
    )
    threshold: float
    best_below_threshold: Optional[float] = Field(
        default=None,
        description="Highest confidence that stayed under the threshold, or null.",
    )
    counts: List[DetectedCount]
    total_objects: int
    inference_ms: float
    model: dict
    image: DetectionImageInfo
    annotated: Optional[str] = Field(
        default=None,
        description="Base64 JPEG data URL of the annotated frame, or null.",
    )


class ErrorResponse(BaseModel):
    """A rejected request."""

    detail: str
