"""Environment-backed API settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _path_setting(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw).expanduser().resolve() if raw else default.resolve()


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    database_path: Path
    uploads_dir: Path
    model_path: Path
    evaluation_path: Path
    cors_origins: tuple[str, ...]
    max_upload_bytes: int = 20 * 1024 * 1024
    max_image_pixels: int = 40_000_000
    confidence_threshold: float | None = None
    inference_image_size: int = 640

    @classmethod
    def from_environment(cls) -> "Settings":
        data_dir = _path_setting("ROADINSPECT_DATA_DIR", REPO_ROOT / "data")
        raw_origins = os.getenv(
            "ROADINSPECT_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        )
        origins = tuple(origin.strip().rstrip("/") for origin in raw_origins.split(",") if origin.strip())
        try:
            max_upload_bytes = int(os.getenv("ROADINSPECT_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
            max_image_pixels = int(os.getenv("ROADINSPECT_MAX_IMAGE_PIXELS", "40000000"))
            raw_confidence = os.getenv("ROADINSPECT_CONFIDENCE")
            confidence_threshold = float(raw_confidence) if raw_confidence is not None else None
            inference_image_size = int(os.getenv("ROADINSPECT_IMAGE_SIZE", "640"))
        except ValueError as exc:
            raise ValueError("RoadInspect numeric environment settings must be valid numbers") from exc

        if max_upload_bytes < 1 or max_image_pixels < 1:
            raise ValueError("Upload byte and pixel limits must be positive")
        if confidence_threshold is not None and not 0 <= confidence_threshold <= 1:
            raise ValueError("ROADINSPECT_CONFIDENCE must be between 0 and 1")
        if inference_image_size < 32:
            raise ValueError("ROADINSPECT_IMAGE_SIZE must be at least 32")

        return cls(
            data_dir=data_dir,
            database_path=_path_setting("ROADINSPECT_DATABASE_PATH", data_dir / "roadinspect.sqlite3"),
            uploads_dir=_path_setting("ROADINSPECT_UPLOADS_DIR", data_dir / "uploads"),
            model_path=_path_setting("ROADINSPECT_MODEL_PATH", data_dir / "models" / "best.pt"),
            evaluation_path=_path_setting("ROADINSPECT_EVALUATION_PATH", REPO_ROOT / "reports" / "evaluation.json"),
            cors_origins=origins,
            max_upload_bytes=max_upload_bytes,
            max_image_pixels=max_image_pixels,
            confidence_threshold=confidence_threshold,
            inference_image_size=inference_image_size,
        )
