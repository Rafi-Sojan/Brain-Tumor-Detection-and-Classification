"""Pydantic response schemas for the research inference API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    """Probability assigned to one configured tumor class."""

    class_name: str = Field(min_length=1)
    probability: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    """Research-only prediction response returned by the API."""

    filename: str = Field(min_length=1)
    predicted_class: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: list[ClassProbability]
    grayscale_image_base64: str | None = None
    gradcam_overlay_base64: str | None = None
    disclaimer: str


class HealthResponse(BaseModel):
    """Liveness/readiness information for operators and orchestrators."""

    status: str
    model_loaded: bool
    device: str | None = None


class MetricsResponse(BaseModel):
    """Process-local request counters exposed for basic monitoring."""

    requests_total: int
    predictions_total: int
    errors_total: int
