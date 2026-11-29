"""Lazy, strict loader for a fine-tuned four-class RoadInspect YOLO model."""

from __future__ import annotations

import re
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from PIL import Image


CLASS_NAMES = (
    "Longitudinal crack",
    "Transverse crack",
    "Alligator crack",
    "Pothole",
)
CLASS_ALIASES = (
    {"d00", "longitudinalcrack", "longitudinalcracks", "d00longitudinalcrack"},
    {"d10", "transversecrack", "transversecracks", "d10transversecrack"},
    {"d20", "alligatorcrack", "alligatorcracks", "aligatorcrack", "d20alligatorcrack"},
    {"d40", "pothole", "potholes", "d40pothole"},
)


@dataclass(frozen=True)
class Detection:
    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class Detector(Protocol):
    version: str

    def predict(self, image: Image.Image) -> list[Detection]: ...


def _normalized_name(name: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def validate_road_damage_names(names: Any) -> None:
    if isinstance(names, dict):
        ordered = [names[key] for key in sorted(names, key=lambda key: int(key))]
    else:
        ordered = list(names)
    if len(ordered) != len(CLASS_NAMES):
        raise ValueError(
            f"Checkpoint has {len(ordered)} classes; RoadInspect requires exactly four RDD2022 classes"
        )
    for class_id, (actual, allowed) in enumerate(zip(ordered, CLASS_ALIASES, strict=True)):
        normalized = _normalized_name(actual)
        if normalized not in allowed:
            raise ValueError(
                f"Checkpoint class {class_id} is {actual!r}; expected {CLASS_NAMES[class_id]!r} or its RDD label"
            )


class UltralyticsDetector:
    def __init__(self, checkpoint: Path, confidence: float = 0.25, image_size: int = 640) -> None:
        # Keep Ultralytics optional for the review app and unit tests when no checkpoint is installed.
        from ultralytics import YOLO  # type: ignore[import-not-found]

        self.model = YOLO(str(checkpoint))
        validate_road_damage_names(self.model.names)
        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        self.version = f"{checkpoint.stem}@sha256:{digest.hexdigest()[:12]}"
        self.confidence = confidence
        self.image_size = image_size

    def predict(self, image: Image.Image) -> list[Detection]:
        results = self.model.predict(
            source=image,
            imgsz=self.image_size,
            conf=self.confidence,
            verbose=False,
        )
        if not results:
            return []
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.tolist()
        confidences = boxes.conf.tolist()
        classes = boxes.cls.tolist()
        detections = []
        for coords, confidence, raw_class in zip(xyxy, confidences, classes, strict=True):
            class_id = int(raw_class)
            if 0 <= class_id < len(CLASS_NAMES):
                detections.append(
                    Detection(
                        class_id=class_id,
                        confidence=float(confidence),
                        x1=float(coords[0]),
                        y1=float(coords[1]),
                        x2=float(coords[2]),
                        y2=float(coords[3]),
                    )
                )
        return detections


def load_detector(
    checkpoint: Path,
    confidence: float,
    image_size: int,
) -> tuple[Detector | None, str | None]:
    if not checkpoint.is_file():
        return None, "No fine-tuned road-damage checkpoint is installed."
    try:
        return UltralyticsDetector(checkpoint, confidence=confidence, image_size=image_size), None
    except Exception as exc:  # model/library failures should not prevent review-history access
        return None, f"Could not load the configured road-damage checkpoint ({type(exc).__name__})."
