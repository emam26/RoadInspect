"""Small dependency-light checks for data conversion and metric/report behavior."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from evaluate import (
    build_flat_evaluation_artifact,
    choose_validation_threshold,
    load_compatible_metric_detail,
    match_predictions,
    resolution_comparison_row,
    summarize,
)
from benchmark_api import has_one_model_version
from provenance import canonical_fingerprint, evaluation_matches_training, load_compatible_evaluation
from roadinspect_data import self_check as data_self_check
from roadinspect_data import write_json


def metric_report_self_check() -> None:
    # Validation fixture: one pothole and a duplicate false detection. A zero
    # false-detection budget selects the score of the true positive only.
    validation_record = {
        "image_id": "val-1",
        "source_image": "synthetic/val.jpg",
        "width": 100,
        "height": 100,
        "objects": [{"class_id": 3, "bbox_xyxy": [10, 10, 30, 30]}],
    }
    validation_gt = {"val-1": [{"class_id": 3, "bbox": [10.0, 10.0, 30.0, 30.0]}]}
    validation_predictions = [
        {"image_id": "val-1", "class_id": 3, "confidence": 0.9, "bbox": [10.0, 10.0, 30.0, 30.0]},
        {"image_id": "val-1", "class_id": 3, "confidence": 0.8, "bbox": [10.0, 10.0, 30.0, 30.0]},
    ]
    selected = choose_validation_threshold(["val-1"], validation_gt, validation_predictions, 0.0)
    assert selected["threshold"] == 0.9, selected
    assert selected["false_detections_per_100"] == 0.0
    matched = match_predictions(["val-1"], validation_gt, validation_predictions, 3, 0.5, 0.0)
    assert (matched["tp"], matched["fp"], matched["fn"]) == (1, 1, 0), matched

    # Test fixture uses the frozen numeric validation threshold. Construct and
    # write the same flat report used by the API, then read it back.
    test_record = {**validation_record, "image_id": "test-1", "source_image": "synthetic/test.jpg"}
    test_gt = {"test-1": [{"class_id": 3, "bbox": [10.0, 10.0, 30.0, 30.0]}]}
    test_predictions = [{"image_id": "test-1", "class_id": 3, "confidence": 0.95, "bbox": [10.0, 10.0, 30.0, 30.0]}]
    test_metrics = summarize("test", [test_record], test_predictions, selected["threshold"], 25.0, selected)
    report = build_flat_evaluation_artifact(
        held_out_country="Japan",
        resolution=640,
        threshold=selected["threshold"],
        validation_false_detections_per_100=selected["false_detections_per_100"],
        test_metrics=test_metrics,
        model_version_id="synthetic@sha256:abc",
        split_version="synthetic-split",
        training_config_fingerprint="synthetic-training-config",
        hardware="Synthetic hardware",
    )
    assert report["available"] is True
    assert report["threshold"] == 0.9
    assert report["pothole_recall"] == 1.0
    assert report["ap_by_class"][3]["class_name"] == "Pothole"
    assert isinstance(report["ap_by_class"][3]["ap_50_95"], (int, float))
    report["resolution_comparison"] = [resolution_comparison_row(report)]
    assert report["resolution_comparison"][0]["resolution"] == 640
    assert report["resolution_comparison"][0]["latency_request_count"] is None
    assert has_one_model_version([{"model_version": "model-a"}, {"model_version": "model-a"}], "model-a")
    assert not has_one_model_version([{"model_version": "model-a"}, {"model_version": "model-b"}], "model-a")
    assert not has_one_model_version([{"model_version": "model-a"}, {"model_version": None}], "model-a")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "reports" / "evaluation.json"
        write_json(path, report)
        reread = json.loads(path.read_text(encoding="utf-8"))
        assert reread["available"] is True
        assert reread["held_out_country"] == "Japan"
        assert reread["holdout_false_detections_per_100"] == 0.0
        assert reread["latency_p95_ms"] is None
    print("RoadInspect metric self-check passed (threshold freeze, one-to-one matching, test report artifact).")


def provenance_self_check() -> None:
    training_config = {
        "base_checkpoint_sha256": "base",
        "train_script_sha256": "script",
        "train_only_yaml_sha256": "yaml",
        "shared_training_args": {"epochs": 1},
        "ultralytics_version": "synthetic",
        "hardware": {"platform": "synthetic"},
    }
    fingerprint = canonical_fingerprint(training_config)
    training = {
        "resolution": 640,
        "model_version": "model@sha256:abc",
        "split_version": "split-a",
        "holdout_country": "Japan",
        "training_config": training_config,
        "training_config_fingerprint": fingerprint,
    }
    evaluation = {
        "available": True,
        "resolution": 640,
        "model_version": training["model_version"],
        "split_version": training["split_version"],
        "held_out_country": training["holdout_country"],
        "training_config_fingerprint": fingerprint,
    }
    assert evaluation_matches_training(evaluation, training)
    assert not evaluation_matches_training({**evaluation, "split_version": "split-b"}, training)
    assert not evaluation_matches_training({**evaluation, "training_config_fingerprint": "stale"}, training)
    with tempfile.TemporaryDirectory() as temp:
        report_dir = Path(temp)
        (report_dir / "training_640_synthetic.json").write_text(json.dumps(training), encoding="utf-8")
        evaluation_path = report_dir / "evaluation_640.json"
        evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")
        assert load_compatible_evaluation(evaluation_path, report_dir, 640, "split-a", "Japan", fingerprint) is not None
        assert load_compatible_evaluation(evaluation_path, report_dir, 640, "split-b", "Japan", fingerprint) is None
        assert load_compatible_evaluation(evaluation_path, report_dir, 640, "split-a", "Japan", "stale") is None
        detail_path = report_dir / "metrics_test_640.json"
        detail = {
            "resolution": 640,
            "model_version": training["model_version"],
            "split_version": training["split_version"],
            "holdout_country": training["holdout_country"],
            "training_config_fingerprint": fingerprint,
            "pothole_size_strata": {"recall": {"small": 0.5, "large": 0.75}},
        }
        detail_path.write_text(json.dumps(detail), encoding="utf-8")
        assert load_compatible_metric_detail(detail_path, evaluation, 640) is not None
        detail_path.write_text(json.dumps({**detail, "model_version": "stale-model"}), encoding="utf-8")
        assert load_compatible_metric_detail(detail_path, evaluation, 640) is None
    print("RoadInspect provenance self-check passed (checkpoint/split/config report compatibility).")


if __name__ == "__main__":
    data_self_check()
    metric_report_self_check()
    provenance_self_check()
