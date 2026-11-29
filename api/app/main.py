"""RoadInspect FastAPI application.

Run from the repository root with:

    uvicorn app.main:app --app-dir api --reload

The API never falls back to a generic detector. If the configured four-class road
damage checkpoint is absent or invalid, history and the labeled demo stay available
while real inference returns HTTP 503.
"""

from __future__ import annotations

import io
import json
import math
import platform
import re
import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Settings
from .database import connect, initialize_database
from .model import CLASS_NAMES, Detection, Detector, load_detector
from .schemas import (
    HealthOut,
    InspectionDetail,
    InspectionListOut,
    ModelResultsOut,
    PredictionOut,
    ReviewIn,
)


API_PREFIX = "/api/v1"
DEMO_INSPECTION_ID = "demo-rdd2022-road-sample"
DEMO_VERSION = "demo-fixture-v1"
DEMO_IMAGE_PATH = Path(__file__).parent / "assets" / "demo-road.svg"
MODEL_RESULTS_FIELDS = (
    "held_out_country",
    "resolution",
    "threshold",
    "validation_false_detections_per_100",
    "holdout_false_detections_per_100",
    "pothole_recall",
    "map_50_95",
    "ap_by_class",
    "resolution_comparison",
    "latency_p50_ms",
    "latency_p95_ms",
    "model_version",
    "split_version",
    "hardware",
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _server_hardware() -> str:
    """Return a compact server-side hardware fingerprint for latency provenance."""
    parts = [platform.platform()]
    processor = platform.processor().strip()
    if processor:
        parts.append(processor)
    try:
        import torch

        if torch.cuda.is_available():
            parts.append(torch.cuda.get_device_name(0))
        else:
            parts.append("CPU inference")
    except Exception:
        parts.append("GPU details unavailable")
    return " · ".join(parts)


def _raise_api_error(status_code: int, code: str, message: str) -> None:
    raise HTTPException(status_code=status_code, detail={"code": code, "message": message})


def _safe_filename(filename: str | None) -> str:
    candidate = (filename or "upload.jpg").replace("\\", "/").split("/")[-1]
    candidate = "".join(char for char in candidate if char >= " " and char != "\x7f")
    candidate = candidate.strip().strip(".")[:120]
    return candidate or "upload.jpg"


def _decode_upload(
    raw: bytes,
    content_type: str | None,
    settings: Settings,
) -> tuple[Image.Image, bytes]:
    allowed_content_types = {None, "", "application/octet-stream", "image/jpeg", "image/png"}
    if content_type and content_type.lower() not in allowed_content_types:
        _raise_api_error(415, "unsupported_media_type", "Upload a JPEG or PNG image.")

    try:
        with Image.open(io.BytesIO(raw)) as image:
            image_format = image.format
            image.verify()
        if image_format not in {"JPEG", "PNG"}:
            _raise_api_error(415, "unsupported_media_type", "Upload a JPEG or PNG image.")
        detected_type = "image/jpeg" if image_format == "JPEG" else "image/png"
        if content_type and content_type.lower() in {"image/jpeg", "image/png"} and content_type.lower() != detected_type:
            _raise_api_error(415, "media_type_mismatch", "The file content does not match its declared image type.")

        with Image.open(io.BytesIO(raw)) as opened:
            normalized = ImageOps.exif_transpose(opened)
            width, height = normalized.size
            if width < 1 or height < 1:
                _raise_api_error(422, "invalid_image", "The image has invalid dimensions.")
            if width * height > settings.max_image_pixels:
                _raise_api_error(413, "image_too_large", "The decoded image exceeds the pixel limit.")
            rgb_image = normalized.convert("RGB")

        encoded = io.BytesIO()
        # Re-encoding removes EXIF and other metadata, and the stored pixels match the
        # coordinate frame returned by inference and used by the browser.
        rgb_image.save(encoded, format="JPEG", quality=94, optimize=True)
        rgb_image.load()
        return rgb_image, encoded.getvalue()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        _raise_api_error(422, "invalid_image", "The uploaded file is not a readable JPEG or PNG image.")


def _as_float(value: Any) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")
    return converted


def _sanitize_detections(
    detections: list[Detection],
    width: int,
    height: int,
) -> list[tuple[int, str, float, float, float, float, float]]:
    clean: list[tuple[int, str, float, float, float, float, float]] = []
    for detection in detections:
        class_id = int(detection.class_id)
        confidence = _as_float(detection.confidence)
        coords = [_as_float(value) for value in (detection.x1, detection.y1, detection.x2, detection.y2)]
        if class_id < 0 or class_id >= len(CLASS_NAMES):
            continue
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            continue
        if not all(math.isfinite(coord) for coord in coords):
            continue
        x1 = min(max(coords[0], 0.0), float(width))
        y1 = min(max(coords[1], 0.0), float(height))
        x2 = min(max(coords[2], 0.0), float(width))
        y2 = min(max(coords[3], 0.0), float(height))
        if x2 <= x1 or y2 <= y1:
            continue
        clean.append((class_id, CLASS_NAMES[class_id], confidence, x1, y1, x2, y2))
    return clean


def _database_detail(database_path: Path, inspection_id: str) -> dict[str, Any] | None:
    with closing(connect(database_path)) as connection:
        inspection = connection.execute(
            "SELECT * FROM inspections WHERE inspection_id = ?",
            (inspection_id,),
        ).fetchone()
        if inspection is None:
            return None
        prediction_rows = connection.execute(
            "SELECT * FROM predictions WHERE inspection_id = ? ORDER BY ordinal",
            (inspection_id,),
        ).fetchall()

    source = str(inspection["source"])
    return {
        "inspection_id": inspection["inspection_id"],
        "filename": inspection["filename"],
        "created_at": inspection["created_at"],
        "width": inspection["width"],
        "height": inspection["height"],
        "model_version": inspection["model_version"],
        "source": source,
        "predictions": [
            {
                "prediction_id": row["prediction_id"],
                "class_id": row["class_id"],
                "class_name": row["class_name"],
                "confidence": row["confidence"],
                "bbox": {"x1": row["x1"], "y1": row["y1"], "x2": row["x2"], "y2": row["y2"]},
                "review_status": row["review_status"],
            }
            for row in prediction_rows
        ],
        "image_url": (
            f"{API_PREFIX}/demo/sample-image"
            if source == "demo"
            else f"{API_PREFIX}/inspections/{inspection_id}/image"
        ),
        "is_demo": source == "demo",
        "demo_note": (
            "Deterministic illustration and fixture boxes; this is not model output or an evaluation result."
            if source == "demo"
            else None
        ),
    }


def _summary_from_row(row: sqlite3.Row) -> dict[str, Any]:
    source = str(row["source"])
    inspection_id = str(row["inspection_id"])
    return {
        "inspection_id": inspection_id,
        "filename": row["filename"],
        "created_at": row["created_at"],
        "prediction_count": int(row["prediction_count"]),
        "reviewed_count": int(row["reviewed_count"]),
        "source": source,
        "image_url": (
            f"{API_PREFIX}/demo/sample-image"
            if source == "demo"
            else f"{API_PREFIX}/inspections/{inspection_id}/image"
        ),
    }


def _ensure_demo_inspection(database_path: Path) -> None:
    with closing(connect(database_path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        exists = connection.execute(
            "SELECT 1 FROM inspections WHERE inspection_id = ?",
            (DEMO_INSPECTION_ID,),
        ).fetchone()
        if exists:
            connection.rollback()
            return
        connection.execute(
            """INSERT INTO inspections
               (inspection_id, filename, created_at, width, height, model_version, source)
               VALUES (?, ?, ?, ?, ?, ?, 'demo')""",
            (DEMO_INSPECTION_ID, "roadinspect-demo.svg", _utc_now(), 1280, 720, DEMO_VERSION),
        )
        fixture_predictions = (
            ("demo-pothole", 0, 3, "Pothole", 0.91, 438.0, 443.0, 650.0, 594.0),
            ("demo-crack", 1, 0, "Longitudinal crack", 0.78, 720.0, 294.0, 846.0, 524.0),
        )
        connection.executemany(
            """INSERT INTO predictions
               (prediction_id, inspection_id, ordinal, class_id, class_name, confidence,
                x1, y1, x2, y2, review_status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')""",
            [
                (prediction_id, DEMO_INSPECTION_ID, ordinal, class_id, class_name, confidence, x1, y1, x2, y2)
                for prediction_id, ordinal, class_id, class_name, confidence, x1, y1, x2, y2 in fixture_predictions
            ],
        )
        connection.commit()


def _unavailable_results(message: str) -> dict[str, Any]:
    return {
        "available": False,
        "held_out_country": None,
        "resolution": None,
        "threshold": None,
        "validation_false_detections_per_100": None,
        "holdout_false_detections_per_100": None,
        "pothole_recall": None,
        "map_50_95": None,
        "ap_by_class": [],
        "resolution_comparison": [],
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "model_version": None,
        "split_version": None,
        "hardware": None,
        "message": message,
    }


def _read_model_results(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return _unavailable_results("No evaluation report has been produced yet.")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            return _unavailable_results("The evaluation report is malformed.")
        result: dict[str, Any] = {"available": bool(report.get("available", True))}
        for field in MODEL_RESULTS_FIELDS:
            result[field] = report.get(field)
        if not result["available"]:
            result["message"] = str(report.get("message") or "Evaluation results are not available.")
        else:
            result["message"] = report.get("message")
            result["ap_by_class"] = _normalize_class_ap(result.get("ap_by_class"))
            comparison = result.get("resolution_comparison")
            result["resolution_comparison"] = [
                {
                    **row,
                    "ap_by_class": _normalize_class_ap(row.get("ap_by_class")),
                }
                for row in comparison
                if isinstance(row, dict) and isinstance(row.get("resolution"), (int, str))
            ] if isinstance(comparison, list) else []
        return result
    except (OSError, UnicodeError, json.JSONDecodeError):
        return _unavailable_results("The evaluation report could not be read.")


def _normalize_class_ap(value: Any) -> list[dict[str, Any]]:
    """Accept detailed code-keyed metrics or the flat share-safe API shape."""
    if isinstance(value, dict):
        rows = []
        for class_name, metric in value.items():
            ap = metric.get("ap_50_95") if isinstance(metric, dict) else metric
            rows.append({"class_name": str(class_name), "ap_50_95": ap})
        return rows
    if isinstance(value, list):
        rows = []
        for metric in value:
            if not isinstance(metric, dict):
                continue
            class_name = metric.get("class_name", metric.get("class_code"))
            if class_name is None:
                continue
            ap = metric.get("ap_50_95", metric.get("ap"))
            if isinstance(ap, dict):
                ap = ap.get("ap_50_95")
            rows.append({"class_name": str(class_name), "ap_50_95": ap})
        return rows
    return []


def _inference_threshold(settings: Settings) -> float:
    """Prefer the frozen evaluation threshold unless an explicit runtime override exists."""
    if settings.confidence_threshold is not None:
        return settings.confidence_threshold
    report = _read_model_results(settings.evaluation_path)
    if report.get("available"):
        threshold = report.get("threshold")
        if isinstance(threshold, (int, float)) and math.isfinite(float(threshold)) and 0 <= threshold <= 1:
            return float(threshold)
    return 0.25


def create_app(settings: Settings | None = None, detector: Detector | None = None) -> FastAPI:
    configured = settings or Settings.from_environment()
    initialize_database(configured.database_path)
    if detector is None:
        loaded_detector, model_error = load_detector(
            configured.model_path,
            confidence=_inference_threshold(configured),
            image_size=configured.inference_image_size,
        )
    else:
        loaded_detector, model_error = detector, None

    app = FastAPI(
        title="RoadInspect API",
        description="Road damage inspection, inference, and review persistence.",
        version="1.0.0",
    )
    app.state.settings = configured
    app.state.detector = loaded_detector
    app.state.model_error = model_error
    app.state.hardware = _server_hardware()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(configured.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.get(f"{API_PREFIX}/health", response_model=HealthOut, tags=["system"])
    def health() -> dict[str, Any]:
        model = app.state.detector
        is_loaded = model is not None
        return {
            "status": "ok" if is_loaded else "degraded",
            "model_loaded": is_loaded,
            "model_version": model.version if is_loaded else None,
            "hardware": app.state.hardware,
            "message": None if is_loaded else app.state.model_error,
        }

    @app.post(
        f"{API_PREFIX}/inspections",
        response_model=InspectionDetail,
        status_code=201,
        tags=["inspections"],
    )
    def create_inspection(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = file.file.read(configured.max_upload_bytes + 1)
        file.file.close()
        if len(raw) > configured.max_upload_bytes:
            _raise_api_error(413, "upload_too_large", "The upload exceeds the 20 MiB limit.")

        normalized_image, normalized_jpeg = _decode_upload(raw, file.content_type, configured)
        image_width, image_height = normalized_image.size
        model: Detector | None = app.state.detector
        if model is None:
            _raise_api_error(
                503,
                "model_unavailable",
                "No fine-tuned road-damage checkpoint is available. Configure ROADINSPECT_MODEL_PATH after training.",
            )

        try:
            detections = model.predict(normalized_image)
        except Exception:
            _raise_api_error(500, "inference_failed", "The configured detector failed while processing this image.")
        predictions = _sanitize_detections(detections, image_width, image_height)

        inspection_id = uuid.uuid4().hex
        created_at = _utc_now()
        safe_filename = _safe_filename(file.filename)
        configured.uploads_dir.mkdir(parents=True, exist_ok=True)
        image_path = configured.uploads_dir / f"{inspection_id}.jpg"
        try:
            image_path.write_bytes(normalized_jpeg)
            with closing(connect(configured.database_path)) as connection:
                connection.execute(
                    """INSERT INTO inspections
                       (inspection_id, filename, created_at, width, height, model_version, source)
                       VALUES (?, ?, ?, ?, ?, ?, 'model')""",
                    (inspection_id, safe_filename, created_at, image_width, image_height, model.version),
                )
                connection.executemany(
                    """INSERT INTO predictions
                       (prediction_id, inspection_id, ordinal, class_id, class_name, confidence,
                        x1, y1, x2, y2, review_status)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')""",
                    [
                        (
                            uuid.uuid4().hex,
                            inspection_id,
                            ordinal,
                            class_id,
                            class_name,
                            confidence,
                            x1,
                            y1,
                            x2,
                            y2,
                        )
                        for ordinal, (class_id, class_name, confidence, x1, y1, x2, y2) in enumerate(predictions)
                    ],
                )
                connection.commit()
        except Exception:
            image_path.unlink(missing_ok=True)
            raise

        detail = _database_detail(configured.database_path, inspection_id)
        assert detail is not None
        return detail

    @app.get(f"{API_PREFIX}/inspections", response_model=InspectionListOut, tags=["inspections"])
    def list_inspections(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        with closing(connect(configured.database_path)) as connection:
            total = int(connection.execute("SELECT COUNT(*) FROM inspections").fetchone()[0])
            rows = connection.execute(
                """SELECT i.inspection_id, i.filename, i.created_at, i.source,
                          COUNT(p.prediction_id) AS prediction_count,
                          COALESCE(SUM(CASE WHEN p.review_status != 'pending' THEN 1 ELSE 0 END), 0)
                              AS reviewed_count
                   FROM inspections AS i
                   LEFT JOIN predictions AS p ON p.inspection_id = i.inspection_id
                   GROUP BY i.inspection_id
                   ORDER BY i.created_at DESC, i.inspection_id ASC
                   LIMIT ?""",
                (limit,),
            ).fetchall()
        return {"items": [_summary_from_row(row) for row in rows], "total": total}

    @app.get(
        f"{API_PREFIX}/inspections/{{inspection_id}}/image",
        tags=["inspections"],
        response_class=FileResponse,
    )
    def get_inspection_image(inspection_id: str) -> FileResponse:
        detail = _database_detail(configured.database_path, inspection_id)
        if detail is None:
            _raise_api_error(404, "inspection_not_found", "Inspection not found.")
        if detail["source"] == "demo":
            return FileResponse(DEMO_IMAGE_PATH, media_type="image/svg+xml")
        image_path = configured.uploads_dir / f"{inspection_id}.jpg"
        if not image_path.is_file():
            _raise_api_error(404, "image_not_found", "The saved inspection image is unavailable.")
        return FileResponse(image_path, media_type="image/jpeg")

    @app.get(
        f"{API_PREFIX}/inspections/{{inspection_id}}",
        response_model=InspectionDetail,
        tags=["inspections"],
    )
    def get_inspection(inspection_id: str) -> dict[str, Any]:
        detail = _database_detail(configured.database_path, inspection_id)
        if detail is None:
            _raise_api_error(404, "inspection_not_found", "Inspection not found.")
        return detail

    @app.patch(
        f"{API_PREFIX}/inspections/{{inspection_id}}/predictions/{{prediction_id}}",
        response_model=PredictionOut,
        tags=["review"],
    )
    def review_prediction(inspection_id: str, prediction_id: str, body: ReviewIn) -> dict[str, Any]:
        with closing(connect(configured.database_path)) as connection:
            cursor = connection.execute(
                """UPDATE predictions SET review_status = ?
                   WHERE prediction_id = ? AND inspection_id = ?""",
                (body.decision, prediction_id, inspection_id),
            )
            if cursor.rowcount == 0:
                _raise_api_error(404, "prediction_not_found", "Prediction not found for this inspection.")
            connection.commit()
            row = connection.execute(
                "SELECT * FROM predictions WHERE prediction_id = ? AND inspection_id = ?",
                (prediction_id, inspection_id),
            ).fetchone()
        assert row is not None
        return {
            "prediction_id": row["prediction_id"],
            "class_id": row["class_id"],
            "class_name": row["class_name"],
            "confidence": row["confidence"],
            "bbox": {"x1": row["x1"], "y1": row["y1"], "x2": row["x2"], "y2": row["y2"]},
            "review_status": row["review_status"],
        }

    @app.get(
        f"{API_PREFIX}/model-results",
        response_model=ModelResultsOut,
        tags=["evaluation"],
    )
    def get_model_results() -> dict[str, Any]:
        return _read_model_results(configured.evaluation_path)

    @app.get(
        f"{API_PREFIX}/demo/sample",
        response_model=InspectionDetail,
        tags=["demo"],
    )
    def demo_sample() -> dict[str, Any]:
        _ensure_demo_inspection(configured.database_path)
        detail = _database_detail(configured.database_path, DEMO_INSPECTION_ID)
        assert detail is not None
        return detail

    @app.get(
        f"{API_PREFIX}/demo/sample-image",
        tags=["demo"],
        response_class=FileResponse,
    )
    def demo_sample_image() -> FileResponse:
        return FileResponse(DEMO_IMAGE_PATH, media_type="image/svg+xml")

    return app


app = create_app()
