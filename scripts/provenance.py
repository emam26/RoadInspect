"""Provenance hashing and compatibility checks shared by training/evaluation tools."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


TRAINING_CONFIG_COMPONENTS = (
    "base_checkpoint_sha256",
    "train_script_sha256",
    "train_only_yaml_sha256",
    "shared_training_args",
    "ultralytics_version",
    "hardware",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_fingerprint(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_training_provenance(report: dict[str, Any]) -> bool:
    config = report.get("training_config")
    fingerprint = report.get("training_config_fingerprint")
    if not isinstance(config, dict) or not fingerprint:
        return False
    if any(key not in config for key in TRAINING_CONFIG_COMPONENTS):
        return False
    return canonical_fingerprint(config) == fingerprint


def training_report_matches(
    report: dict[str, Any], resolution: int, model_version: str, split_version: str, holdout_country: str | None = None
) -> bool:
    return bool(
        validate_training_provenance(report)
        and report.get("resolution") == resolution
        and report.get("model_version") == model_version
        and report.get("split_version") == split_version
        and (holdout_country is None or report.get("holdout_country") == holdout_country)
    )


def find_training_report(
    report_dir: Path,
    resolution: int,
    model_version: str,
    split_version: str,
    holdout_country: str | None = None,
    explicit_path: Path | None = None,
) -> dict[str, Any]:
    candidates = [explicit_path] if explicit_path else sorted(report_dir.glob(f"training_{resolution}_*.json"))
    valid = []
    for path in candidates:
        if path is None or not path.is_file():
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if training_report_matches(report, resolution, model_version, split_version, holdout_country):
            valid.append(report)
    if not valid:
        raise ValueError(
            f"no valid training provenance report matches resolution={resolution}, model={model_version}, "
            f"split={split_version}, holdout={holdout_country}; run scripts/train.py for this configuration"
        )
    fingerprints = {report["training_config_fingerprint"] for report in valid}
    if len(fingerprints) > 1:
        raise ValueError("multiple matching training reports disagree on the training configuration fingerprint")
    return valid[0]


def evaluation_matches_training(
    evaluation: dict[str, Any],
    training: dict[str, Any],
    resolution: int | None = None,
    split_version: str | None = None,
    holdout_country: str | None = None,
) -> bool:
    expected_resolution = resolution if resolution is not None else training.get("resolution")
    expected_split = split_version if split_version is not None else training.get("split_version")
    expected_country = holdout_country if holdout_country is not None else training.get("holdout_country")
    return bool(
        evaluation.get("available") is True
        and validate_training_provenance(training)
        and evaluation.get("model_version") == training.get("model_version")
        and evaluation.get("resolution") == expected_resolution
        and evaluation.get("split_version") == expected_split
        and evaluation.get("held_out_country") == expected_country
        and evaluation.get("training_config_fingerprint") == training.get("training_config_fingerprint")
    )


def load_compatible_evaluation(
    path: Path,
    report_dir: Path,
    resolution: int,
    split_version: str,
    holdout_country: str,
    training_config_fingerprint: str,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        evaluation = json.loads(path.read_text(encoding="utf-8"))
        version = evaluation.get("model_version")
        training = find_training_report(report_dir, resolution, version, split_version, holdout_country)
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return None
    if not evaluation_matches_training(evaluation, training, resolution, split_version, holdout_country):
        return None
    if training.get("training_config_fingerprint") != training_config_fingerprint:
        return None
    return evaluation
