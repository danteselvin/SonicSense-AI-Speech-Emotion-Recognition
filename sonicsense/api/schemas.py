"""Stable response contracts for the frontend and local clients."""

from pydantic import BaseModel


class ModelScore(BaseModel):
    label: str
    score: float


class AudioQuality(BaseModel):
    duration_seconds: float
    source_sample_rate: int
    channels: int
    rms: float
    warnings: list[str]


class Prediction(BaseModel):
    label: str
    model_scores: list[ModelScore]
    model_version: str
    audio: AudioQuality
    processing_ms: float
    scores_calibrated: bool = False
