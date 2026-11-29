from __future__ import annotations

import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import _inference_threshold, create_app
from app.model import Detection, validate_road_damage_names


class FakeDetector:
    version = "roadinspect-test-v1"

    def __init__(self) -> None:
        self.seen_size: tuple[int, int] | None = None

    def predict(self, image: Image.Image) -> list[Detection]:
        self.seen_size = image.size
        width, height = image.size
        return [
            Detection(3, 0.92, 2, 3, width - 1, height - 1),
            Detection(1, 0.71, -10, -10, 8, 10),
            Detection(8, 0.99, 1, 1, 5, 5),
            Detection(0, float("nan"), 1, 1, 5, 5),
        ]


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "data_dir": tmp_path / "data",
        "database_path": tmp_path / "data" / "roadinspect.sqlite3",
        "uploads_dir": tmp_path / "data" / "uploads",
        "model_path": tmp_path / "models" / "best.pt",
        "evaluation_path": tmp_path / "reports" / "evaluation.json",
        "cors_origins": ("http://localhost:5173",),
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def make_image_bytes(
    size: tuple[int, int] = (40, 20),
    fmt: str = "PNG",
    orientation: int | None = None,
) -> bytes:
    image = Image.new("RGB", size, color=(64, 80, 96))
    output = io.BytesIO()
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        image.save(output, format=fmt, exif=exif)
    else:
        image.save(output, format=fmt)
    return output.getvalue()


def test_health_and_real_upload_exposes_checkpoint_blocker(tmp_path: Path) -> None:
    client = TestClient(create_app(settings=make_settings(tmp_path), detector=None))

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is False
    assert health.json()["status"] == "degraded"
    assert isinstance(health.json()["hardware"], str)

    response = client.post(
        "/api/v1/inspections",
        files={"file": ("road.png", make_image_bytes(), "image/png")},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "model_unavailable"
    assert client.get("/api/v1/inspections").json() == {"items": [], "total": 0}


def test_upload_applies_exif_orientation_clips_boxes_and_reopens_review(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    detector = FakeDetector()
    client = TestClient(create_app(settings=settings, detector=detector))

    response = client.post(
        "/api/v1/inspections",
        files={"file": ("nested\\street.png", make_image_bytes(orientation=6), "image/png")},
    )
    assert response.status_code == 201, response.text
    detail = response.json()
    assert detail["filename"] == "street.png"
    assert detail["width"] == 20
    assert detail["height"] == 40
    assert detector.seen_size == (20, 40)
    assert detail["source"] == "model"
    assert detail["model_version"] == "roadinspect-test-v1"
    assert detail["image_url"] == f"/api/v1/inspections/{detail['inspection_id']}/image"
    assert len(detail["predictions"]) == 2
    assert detail["predictions"][0]["class_name"] == "Pothole"
    assert detail["predictions"][0]["bbox"] == {"x1": 2.0, "y1": 3.0, "x2": 19.0, "y2": 39.0}
    assert detail["predictions"][1]["bbox"] == {"x1": 0.0, "y1": 0.0, "x2": 8.0, "y2": 10.0}

    saved_image = client.get(detail["image_url"])
    assert saved_image.status_code == 200
    assert saved_image.headers["content-type"].startswith("image/jpeg")
    with Image.open(io.BytesIO(saved_image.content)) as stored:
        assert stored.size == (20, 40)

    prediction_id = detail["predictions"][0]["prediction_id"]
    reviewed = client.patch(
        f"/api/v1/inspections/{detail['inspection_id']}/predictions/{prediction_id}",
        json={"decision": "confirmed"},
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["review_status"] == "confirmed"
    reopened = client.get(f"/api/v1/inspections/{detail['inspection_id']}")
    assert reopened.json()["predictions"][0]["review_status"] == "confirmed"

    history = client.get("/api/v1/inspections").json()
    assert history["total"] == 1
    assert history["items"][0]["prediction_count"] == 2
    assert history["items"][0]["reviewed_count"] == 1


def test_invalid_image_and_unsupported_type_are_rejected(tmp_path: Path) -> None:
    client = TestClient(create_app(settings=make_settings(tmp_path), detector=FakeDetector()))

    invalid_bytes = client.post(
        "/api/v1/inspections",
        files={"file": ("not-image.jpg", b"not an image", "image/jpeg")},
    )
    assert invalid_bytes.status_code == 422
    assert invalid_bytes.json()["detail"]["code"] == "invalid_image"

    unsupported = client.post(
        "/api/v1/inspections",
        files={"file": ("sample.gif", b"GIF89a", "image/gif")},
    )
    assert unsupported.status_code == 415
    assert unsupported.json()["detail"]["code"] == "unsupported_media_type"

    mismatch = client.post(
        "/api/v1/inspections",
        files={"file": ("sample.png", make_image_bytes(fmt="JPEG"), "image/png")},
    )
    assert mismatch.status_code == 415
    assert mismatch.json()["detail"]["code"] == "media_type_mismatch"


def test_demo_fixture_is_explicit_persistent_and_has_aligned_image(tmp_path: Path) -> None:
    client = TestClient(create_app(settings=make_settings(tmp_path), detector=None))
    sample = client.get("/api/v1/demo/sample")
    assert sample.status_code == 200
    detail = sample.json()
    assert detail["is_demo"] is True
    assert detail["source"] == "demo"
    assert detail["width"] == 1280
    assert detail["height"] == 720
    assert "not model output" in detail["demo_note"]
    assert len(detail["predictions"]) == 2

    image = client.get(detail["image_url"])
    assert image.status_code == 200
    assert image.headers["content-type"].startswith("image/svg+xml")
    assert b"1280" in image.content

    decision = client.patch(
        f"/api/v1/inspections/{detail['inspection_id']}/predictions/demo-pothole",
        json={"decision": "dismissed"},
    )
    assert decision.status_code == 200
    assert client.get("/api/v1/demo/sample").json()["predictions"][0]["review_status"] == "dismissed"


def test_model_results_are_unavailable_until_a_report_exists_then_use_flat_schema(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    client = TestClient(create_app(settings=settings, detector=None))
    unavailable = client.get("/api/v1/model-results").json()
    assert unavailable["available"] is False
    assert unavailable["held_out_country"] is None
    assert unavailable["ap_by_class"] == []

    settings.evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    settings.evaluation_path.write_text(
        json.dumps(
            {
                "available": True,
                "held_out_country": "Japan",
                "resolution": 640,
                "threshold": 0.37,
                "validation_false_detections_per_100": 24.2,
                "holdout_false_detections_per_100": 31.0,
                "pothole_recall": 0.73,
                "map_50_95": 0.41,
                "ap_by_class": [{"class_name": "Pothole", "ap_50_95": 0.52}],
                "resolution_comparison": [
                    {
                        "resolution": 640,
                        "model_version": "test",
                        "threshold": 0.37,
                        "validation_false_detections_per_100": 24.2,
                        "holdout_false_detections_per_100": 31.0,
                        "pothole_recall": 0.73,
                        "map_50_95": 0.41,
                        "ap_by_class": {"Pothole": {"ap_50_95": 0.52}},
                        "latency_p50_ms": 44.0,
                        "latency_p95_ms": 82.0,
                    }
                ],
                "latency_p50_ms": 44.0,
                "latency_p95_ms": 82.0,
                "model_version": "test",
                "split_version": "v1",
                "hardware": "CPU test",
            }
        ),
        encoding="utf-8",
    )
    available = client.get("/api/v1/model-results").json()
    assert available["available"] is True
    assert available["held_out_country"] == "Japan"
    assert available["pothole_recall"] == 0.73
    assert available["ap_by_class"] == [{"class_name": "Pothole", "ap_50_95": 0.52}]
    assert available["resolution_comparison"][0]["ap_by_class"] == [
        {"class_name": "Pothole", "ap_50_95": 0.52}
    ]


def test_prediction_must_belong_to_inspection(tmp_path: Path) -> None:
    client = TestClient(create_app(settings=make_settings(tmp_path), detector=FakeDetector()))
    response = client.patch(
        "/api/v1/inspections/does-not-exist/predictions/also-missing",
        json={"decision": "confirmed"},
    )
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "prediction_not_found"


def test_server_uses_frozen_evaluation_threshold_unless_overridden(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    settings.evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    settings.evaluation_path.write_text(
        json.dumps({"available": True, "threshold": 0.43}),
        encoding="utf-8",
    )
    assert _inference_threshold(settings) == 0.43

    override = make_settings(tmp_path / "override", confidence_threshold=0.18)
    assert _inference_threshold(override) == 0.18


def test_model_class_names_reject_generic_detector_labels() -> None:
    validate_road_damage_names(["D00", "D10", "D20", "D40"])
    validate_road_damage_names(
        ["Longitudinal crack", "Transverse crack", "Alligator crack", "Pothole"]
    )
    try:
        validate_road_damage_names(["person", "car", "truck", "bus"])
    except ValueError as exc:
        assert "requires exactly four RDD2022 classes" not in str(exc)
    else:
        raise AssertionError("generic detector classes must be rejected")
