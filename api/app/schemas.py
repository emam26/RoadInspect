"""Stable API v1 response and request schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class APIModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class BoundingBox(APIModel):
    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float = Field(gt=0)
    y2: float = Field(gt=0)


class PredictionOut(APIModel):
    prediction_id: str
    class_id: int = Field(ge=0, le=3)
    class_name: str
    confidence: float = Field(ge=0, le=1)
    bbox: BoundingBox
    review_status: Literal["pending", "confirmed", "dismissed"]


class InspectionDetail(APIModel):
    inspection_id: str
    filename: str
    created_at: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    model_version: str
    source: Literal["model", "demo"]
    predictions: list[PredictionOut]
    image_url: str
    is_demo: bool = False
    demo_note: str | None = None


class InspectionSummary(APIModel):
    inspection_id: str
    filename: str
    created_at: str
    prediction_count: int = Field(ge=0)
    reviewed_count: int = Field(ge=0)
    source: Literal["model", "demo"]
    image_url: str


class InspectionListOut(APIModel):
    items: list[InspectionSummary]
    total: int = Field(ge=0)


class HealthOut(APIModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
    hardware: str | None = None
    message: str | None = None


class ReviewIn(APIModel):
    decision: Literal["confirmed", "dismissed"]


class ClassAP(APIModel):
    class_name: str
    ap_50_95: float | None = None


class ResolutionResult(APIModel):
    resolution: int | str
    model_version: str | None = None
    threshold: float | None = None
    validation_false_detections_per_100: float | None = None
    holdout_false_detections_per_100: float | None = None
    pothole_recall: float | None = None
    map_50_95: float | None = None
    ap_by_class: list[ClassAP] = Field(default_factory=list)
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_hardware: str | None = None
    latency_request_count: int | None = None
    latency_concurrency: int | None = None


class ModelResultsOut(APIModel):
    available: bool
    held_out_country: str | None = None
    resolution: int | str | None = None
    threshold: float | None = None
    validation_false_detections_per_100: float | None = None
    holdout_false_detections_per_100: float | None = None
    pothole_recall: float | None = None
    map_50_95: float | None = None
    ap_by_class: list[ClassAP] = Field(default_factory=list)
    resolution_comparison: list[ResolutionResult] = Field(default_factory=list)
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    model_version: str | None = None
    split_version: str | None = None
    hardware: str | None = None
    message: str | None = None
