"""Generate held-out predictions, select a validation threshold, and report metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from provenance import find_training_report, load_compatible_evaluation
from roadinspect_data import CLASS_CODES, CLASS_NAMES, write_json


IOU_THRESHOLDS = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
POTHOLE_CLASS_ID = 3
PREDICTION_FLOOR = 0.001
SMALL_OBJECT_MAX_AREA_AT_640 = (32.0 / 640.0) ** 2


def box_iou(left: list[float], right: list[float]) -> float:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def average_precision(recall: list[float], precision: list[float]) -> float:
    """101-point interpolated AP, matching the common COCO interpolation rule."""
    if not recall:
        return 0.0
    return sum(max((p for r, p in zip(recall, precision) if r >= level), default=0.0) for level in (i / 100 for i in range(101))) / 101.0


def _ground_truths(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        record["image_id"]: [
            {"class_id": obj["class_id"], "bbox": [float(v) for v in obj["bbox_xyxy"]]}
            for obj in record["objects"]
        ]
        for record in records
    }


def _predictions_by_image(predictions: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for prediction in predictions:
        by_image[prediction["image_id"]].append(prediction)
    return by_image


def match_predictions(
    image_ids: list[str],
    ground_truths: dict[str, list[dict[str, Any]]],
    predictions: list[dict[str, Any]],
    class_id: int,
    iou_threshold: float,
    confidence_threshold: float = 0.0,
) -> dict[str, Any]:
    """Greedy score-ordered one-to-one matching for a single class and IoU."""
    candidates = [
        prediction
        for prediction in predictions
        if prediction["class_id"] == class_id and prediction["confidence"] >= confidence_threshold
    ]
    candidates.sort(key=lambda row: (-row["confidence"], row["image_id"], row["bbox"]))
    gt_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for image_id in image_ids:
        for index, gt in enumerate(ground_truths.get(image_id, [])):
            if gt["class_id"] == class_id:
                gt_by_image[image_id].append({**gt, "gt_index": index, "matched": False})
    total_gt = sum(len(rows) for rows in gt_by_image.values())
    tp_flags: list[int] = []
    fp_flags: list[int] = []
    matched_predictions: list[tuple[dict[str, Any], dict[str, Any]]] = []
    false_positives: list[dict[str, Any]] = []
    for prediction in candidates:
        available = [gt for gt in gt_by_image[prediction["image_id"]] if not gt["matched"]]
        best = max(available, key=lambda gt: box_iou(prediction["bbox"], gt["bbox"]), default=None)
        if best is not None and box_iou(prediction["bbox"], best["bbox"]) >= iou_threshold:
            best["matched"] = True
            tp_flags.append(1)
            fp_flags.append(0)
            matched_predictions.append((prediction, best))
        else:
            tp_flags.append(0)
            fp_flags.append(1)
            false_positives.append(prediction)
    true_positives = sum(tp_flags)
    false_positive_count = sum(fp_flags)
    return {
        "total_gt": total_gt,
        "tp": true_positives,
        "fp": false_positive_count,
        "fn": total_gt - true_positives,
        "recall": true_positives / total_gt if total_gt else None,
        "precision": true_positives / (true_positives + false_positive_count) if true_positives + false_positive_count else 0.0,
        "tp_flags": tp_flags,
        "fp_flags": fp_flags,
        "matched": matched_predictions,
        "false_positives": false_positives,
        "false_negatives": [
            {"image_id": image_id, "gt_index": gt["gt_index"], "bbox": gt["bbox"]}
            for image_id, rows in gt_by_image.items()
            for gt in rows
            if not gt["matched"]
        ],
        "candidates": candidates,
    }


def class_ap(
    image_ids: list[str], ground_truths: dict[str, list[dict[str, Any]]], predictions: list[dict[str, Any]], class_id: int
) -> dict[str, Any]:
    count = sum(1 for image_id in image_ids for gt in ground_truths.get(image_id, []) if gt["class_id"] == class_id)
    by_iou: dict[str, float | None] = {}
    for threshold in IOU_THRESHOLDS:
        matched = match_predictions(image_ids, ground_truths, predictions, class_id, threshold)
        if count == 0:
            by_iou[f"{threshold:.2f}"] = None
            continue
        cumulative_tp, cumulative_fp = 0, 0
        recalls, precisions = [], []
        for is_tp, is_fp in zip(matched["tp_flags"], matched["fp_flags"]):
            cumulative_tp += is_tp
            cumulative_fp += is_fp
            recalls.append(cumulative_tp / count)
            precisions.append(cumulative_tp / (cumulative_tp + cumulative_fp))
        by_iou[f"{threshold:.2f}"] = average_precision(recalls, precisions)
    valid = [value for value in by_iou.values() if value is not None]
    return {
        "ground_truth_instances": count,
        "ap_50": by_iou["0.50"],
        "ap_50_95": sum(valid) / len(valid) if valid else None,
        "ap_by_iou": by_iou,
    }


def choose_validation_threshold(
    image_ids: list[str], ground_truths: dict[str, list[dict[str, Any]]], predictions: list[dict[str, Any]], budget_per_100: float
) -> dict[str, Any]:
    total_gt = sum(1 for image_id in image_ids for gt in ground_truths.get(image_id, []) if gt["class_id"] == POTHOLE_CLASS_ID)
    if total_gt == 0:
        raise ValueError("validation has no labeled potholes; confidence threshold cannot be selected")
    scores = sorted(
        {float(p["confidence"]) for p in predictions if p["class_id"] == POTHOLE_CLASS_ID and p["confidence"] >= PREDICTION_FLOOR},
        reverse=True,
    )
    if not scores:
        return {"threshold": 1.000001, "false_detections_per_100": 0.0, "pothole_recall": 0.0, "true_positives": 0, "false_positives": 0, "budget_per_100_images": budget_per_100}
    matched = match_predictions(image_ids, ground_truths, predictions, POTHOLE_CLASS_ID, 0.50, PREDICTION_FLOOR)
    # match_predictions is sorted by score. Evaluate only after every tied-score
    # group has been included so threshold behavior is deterministic.
    cumulative_tp = 0
    cumulative_fp = 0
    points = []
    cursor = 0
    candidates = matched["candidates"]
    for score in scores:
        while cursor < len(candidates) and candidates[cursor]["confidence"] == score:
            cumulative_tp += matched["tp_flags"][cursor]
            cumulative_fp += matched["fp_flags"][cursor]
            cursor += 1
        fp_per_100 = cumulative_fp / len(image_ids) * 100.0
        recall = cumulative_tp / total_gt
        precision = cumulative_tp / (cumulative_tp + cumulative_fp) if cumulative_tp + cumulative_fp else 0.0
        points.append({"threshold": score, "false_detections_per_100": fp_per_100, "pothole_recall": recall, "precision": precision, "true_positives": cumulative_tp, "false_positives": cumulative_fp})
    feasible = [point for point in points if point["false_detections_per_100"] <= budget_per_100]
    if not feasible:
        # Empty prediction set always satisfies the budget and prevents a false
        # claim when the lowest returned confidence already exceeds it.
        return {"threshold": 1.000001, "false_detections_per_100": 0.0, "pothole_recall": 0.0, "precision": 0.0, "true_positives": 0, "false_positives": 0, "budget_per_100_images": budget_per_100}
    chosen = max(feasible, key=lambda point: (point["pothole_recall"], point["precision"], point["threshold"]))
    return {**chosen, "budget_per_100_images": budget_per_100}


def compute_size_recall(
    records_by_id: dict[str, dict[str, Any]],
    image_ids: list[str],
    ground_truths: dict[str, list[dict[str, Any]]],
    predictions: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    matched = match_predictions(image_ids, ground_truths, predictions, POTHOLE_CLASS_ID, 0.50, threshold)
    matched_gt = {(prediction["image_id"], gt["gt_index"]) for prediction, gt in matched["matched"]}
    counts = {"small": 0, "large": 0}
    found = {"small": 0, "large": 0}
    misses = {"small": [], "large": []}
    for image_id in image_ids:
        record = records_by_id[image_id]
        image_area = float(record["width"] * record["height"])
        for original_index, obj in enumerate(record["objects"]):
            if obj["class_id"] != POTHOLE_CLASS_ID:
                continue
            x0, y0, x1, y1 = obj["bbox_xyxy"]
            area_ratio = max(0.0, (x1 - x0) * (y1 - y0)) / image_area
            category = "small" if area_ratio < SMALL_OBJECT_MAX_AREA_AT_640 else "large"
            counts[category] += 1
            # In ground_truths, index includes all classes; this matches original_index.
            if (image_id, original_index) in matched_gt:
                found[category] += 1
            else:
                misses[category].append({"image_id": image_id, "bbox": [x0, y0, x1, y1], "area_fraction": area_ratio})
    return {
        "size_definition": "small if normalized bbox area < (32/640)^2; large otherwise",
        "counts": counts,
        "true_positives": found,
        "recall": {key: found[key] / counts[key] if counts[key] else None for key in counts},
        "misses_count": {key: len(misses[key]) for key in misses},
        "misses_sample": {key: rows[:100] for key, rows in misses.items()},
    }


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": platform.platform(), "processor": platform.processor() or None}
    try:
        import torch

        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["cuda"] = torch.version.cuda if torch.cuda.is_available() else None
    except ImportError:
        info["torch"] = None
        info["gpu"] = None
        info["cuda"] = None
    return info


def hardware_summary() -> str:
    info = hardware_info()
    parts = [f"{info['platform']}"]
    if info.get("gpu"):
        parts.append(f"GPU: {info['gpu']}")
        if info.get("cuda"):
            parts.append(f"CUDA {info['cuda']}")
    elif info.get("processor"):
        parts.append(f"CPU: {info['processor']}")
    if info.get("torch"):
        parts.append(f"PyTorch {info['torch']}")
    return "; ".join(parts)


def git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def safe_report_path(path: Path) -> str:
    """Keep generated reports repository-relative, or fall back to a basename."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def model_version(model_path: Path) -> str:
    digest = hashlib.sha256()
    with model_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"{model_path.stem}@sha256:{digest.hexdigest()[:12]}"


def _safe_image_path(dataset_root: Path, record: dict[str, Any], split: str) -> Path:
    suffix = Path(record["source_image"]).suffix.casefold()
    country = "".join(char if char.isalnum() or char in "_-" else "_" for char in record["country"])
    filename = f"{country}_{record['image_id']}{suffix}"
    return dataset_root / "images" / split / filename


def infer(args: argparse.Namespace, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("Ultralytics is required to run evaluation") from error
    model = YOLO(args.model)
    images = [str(_safe_image_path(Path(args.dataset_root), record, args.split)) for record in records]
    missing = [path for path in images if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} converted images are missing; first: {missing[0]}; run roadinspect_data.py convert")
    results = model.predict(
        source=images,
        imgsz=args.imgsz,
        conf=PREDICTION_FLOOR,
        iou=0.7,
        max_det=300,
        verbose=False,
        stream=False,
    )
    if len(results) != len(records):
        raise RuntimeError(f"inference returned {len(results)} results for {len(records)} images")
    predictions = []
    for record, result in zip(records, results):
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu().tolist()
        scores = boxes.conf.cpu().tolist()
        classes = boxes.cls.cpu().tolist()
        for box, score, class_value in zip(xyxy, scores, classes):
            class_id = int(class_value)
            if class_id not in range(len(CLASS_CODES)):
                continue
            predictions.append({
                "image_id": record["image_id"],
                "source_image": record["source_image"],
                "class_id": class_id,
                "class_code": CLASS_CODES[class_id],
                "confidence": float(score),
                "bbox": [float(value) for value in box],
            })
    return predictions


def summarize(
    split: str,
    records: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    confidence_threshold: float,
    budget: float,
    validation_threshold: dict[str, Any] | None,
) -> dict[str, Any]:
    image_ids = [record["image_id"] for record in records]
    gt = _ground_truths(records)
    per_class = {code: class_ap(image_ids, gt, predictions, class_id) for class_id, code in enumerate(CLASS_CODES)}
    present_aps = [row["ap_50_95"] for row in per_class.values() if row["ap_50_95"] is not None]
    metrics = match_predictions(image_ids, gt, predictions, POTHOLE_CLASS_ID, 0.50, confidence_threshold)
    false_rate = metrics["fp"] / len(image_ids) * 100.0 if image_ids else None
    records_by_id = {record["image_id"]: record for record in records}
    size = compute_size_recall(records_by_id, image_ids, gt, predictions, confidence_threshold)
    report = {
        "split": split,
        "image_count": len(records),
        "prediction_count_at_floor": len(predictions),
        "confidence_threshold": confidence_threshold,
        "pothole_recall_at_iou_0_50": metrics["recall"],
        "pothole_true_positives": metrics["tp"],
        "pothole_false_positives": metrics["fp"],
        "pothole_false_negatives": metrics["fn"],
        "pothole_false_detections_per_100_images": false_rate,
        "ap_by_class": per_class,
        "map_50_95": sum(present_aps) / len(present_aps) if present_aps else None,
        "map_class_average_excludes_classes_with_no_ground_truth": True,
        "ap_interpolation": "101-point interpolated precision-recall AP",
        "iou_thresholds": list(IOU_THRESHOLDS),
        "pothole_size_strata": size,
        "false_positives_sample": [
            {"image_id": row["image_id"], "source_image": row["source_image"], "confidence": row["confidence"], "bbox": row["bbox"]}
            for row in metrics["false_positives"][:100]
        ],
        "false_negatives_sample": [
            {"image_id": row["image_id"], "source_image": records_by_id[row["image_id"]]["source_image"], "bbox": row["bbox"]}
            for row in metrics["false_negatives"][:100]
        ],
        "validation_threshold": validation_threshold,
        "latency_ms": None,
        "latency_note": "API latency is measured separately by scripts/benchmark_api.py.",
    }
    return report


def build_flat_evaluation_artifact(
    *,
    held_out_country: str,
    resolution: int,
    threshold: float,
    validation_false_detections_per_100: float | None,
    test_metrics: dict[str, Any],
    model_version_id: str,
    split_version: str,
    training_config_fingerprint: str,
    hardware: str | None,
) -> dict[str, Any]:
    """Build the stable, frontend-facing held-out result contract."""
    detailed_ap = test_metrics["ap_by_class"]
    flat_ap = [
        {
            "class_code": code,
            "class_name": CLASS_NAMES[class_id],
            "ap_50_95": detailed_ap[code]["ap_50_95"],
        }
        for class_id, code in enumerate(CLASS_CODES)
    ]
    return {
        "available": True,
        "held_out_country": held_out_country,
        "resolution": resolution,
        "threshold": float(threshold),
        "validation_false_detections_per_100": validation_false_detections_per_100,
        "holdout_false_detections_per_100": test_metrics["pothole_false_detections_per_100_images"],
        "pothole_recall": test_metrics["pothole_recall_at_iou_0_50"],
        "map_50_95": test_metrics["map_50_95"],
        "ap_by_class": flat_ap,
        "resolution_comparison": [],
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "latency_hardware": None,
        "latency_request_count": None,
        "latency_concurrency": None,
        "model_version": model_version_id,
        "split_version": split_version,
        "training_config_fingerprint": training_config_fingerprint,
        "hardware": hardware,
    }


def resolution_comparison_row(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "resolution": result["resolution"],
        "model_version": result["model_version"],
        "training_config_fingerprint": result.get("training_config_fingerprint"),
        "threshold": result["threshold"],
        "validation_false_detections_per_100": result["validation_false_detections_per_100"],
        "holdout_false_detections_per_100": result["holdout_false_detections_per_100"],
        "pothole_recall": result["pothole_recall"],
        "map_50_95": result["map_50_95"],
        "ap_by_class": result["ap_by_class"],
        "latency_p50_ms": result["latency_p50_ms"],
        "latency_p95_ms": result["latency_p95_ms"],
        "latency_hardware": result.get("latency_hardware"),
        "latency_request_count": result.get("latency_request_count"),
        "latency_concurrency": result.get("latency_concurrency"),
    }


def delta_from_nested(left: dict[str, Any], right: dict[str, Any], path: tuple[str, ...]) -> float | None:
    left_value: Any = left
    right_value: Any = right
    for key in path:
        left_value = left_value.get(key) if isinstance(left_value, dict) else None
        right_value = right_value.get(key) if isinstance(right_value, dict) else None
    if isinstance(left_value, (int, float)) and isinstance(right_value, (int, float)):
        return float(left_value - right_value)
    return None


def load_compatible_metric_detail(path: Path, flat_report: dict[str, Any], resolution: int) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        detail = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    keys = ("model_version", "split_version", "resolution", "training_config_fingerprint")
    if any(detail.get(key) != flat_report.get(key) for key in keys):
        return None
    if detail.get("holdout_country") != flat_report.get("held_out_country"):
        return None
    if detail.get("resolution") != resolution:
        return None
    return detail


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--manifest", default="data/processed/rdd2022_split_v1.json")
    parser.add_argument("--dataset-root", default="data/processed/rdd2022")
    parser.add_argument("--model", default="data/models/best.pt")
    parser.add_argument("--imgsz", type=int, choices=(640, 960), required=True)
    parser.add_argument("--budget-fp-per-100", type=float, default=25.0)
    parser.add_argument("--min-validation-pothole-images", type=int, default=20)
    parser.add_argument("--threshold-report", default=None, help="required for test; a validation report for the same model and split")
    parser.add_argument("--training-report", default=None, help="training provenance JSON; auto-discovered from reports/training_<resolution>_*.json by default")
    parser.add_argument("--output", default=None, help="detailed metrics JSON path")
    parser.add_argument("--predictions-out", default=None)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise SystemExit("unsupported split manifest format")
    records = [record for record in manifest["images"] if record["split"] == args.split]
    if not records:
        raise SystemExit(f"split {args.split!r} has no images")
    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"checkpoint not found: {model_path}")
    version = model_version(model_path)
    try:
        training_report = find_training_report(
            Path("reports"),
            args.imgsz,
            version,
            manifest["split_version"],
            manifest["holdout_country"],
            Path(args.training_report) if args.training_report else None,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    training_fingerprint = training_report["training_config_fingerprint"]
    val_threshold: dict[str, Any] | None = None
    if args.split == "val":
        val_positive_images = sum(1 for record in records if any(obj["class_id"] == POTHOLE_CLASS_ID for obj in record["objects"]))
        if val_positive_images < args.min_validation_pothole_images:
            raise SystemExit(f"validation has {val_positive_images} pothole-positive images; threshold selection requires at least {args.min_validation_pothole_images}")
    else:
        if not args.threshold_report:
            raise SystemExit("test evaluation requires --threshold-report from the validation run; do not tune on the holdout")
        val_threshold = json.loads(Path(args.threshold_report).read_text(encoding="utf-8"))
        if val_threshold.get("split") != "val":
            raise SystemExit("threshold report must come from validation")
        if val_threshold.get("model_version") != version:
            raise SystemExit("threshold report and test evaluation must use the same checkpoint")
        if val_threshold.get("split_version") != manifest.get("split_version"):
            raise SystemExit("threshold report belongs to a different split manifest")
        if val_threshold.get("resolution") != args.imgsz:
            raise SystemExit("threshold report and test evaluation must use the same resolution")
        if val_threshold.get("training_config_fingerprint") != training_fingerprint:
            raise SystemExit("threshold report belongs to a different matched training setup")
    predictions = infer(args, records)
    gt = _ground_truths(records)
    image_ids = [record["image_id"] for record in records]
    if args.split == "val":
        threshold = choose_validation_threshold(image_ids, gt, predictions, args.budget_fp_per_100)
    else:
        threshold = val_threshold["threshold"]
    confidence_threshold = float(threshold["threshold"] if isinstance(threshold, dict) else threshold)
    detailed_metrics = summarize(args.split, records, predictions, confidence_threshold, args.budget_fp_per_100, val_threshold)
    created = datetime.now(timezone.utc).isoformat()
    prediction_output = Path(args.predictions_out or f"reports/predictions_{args.split}_{args.imgsz}.json")
    write_json(prediction_output, {
        "created_utc": created,
        "model_version": version,
        "split_version": manifest["split_version"],
        "training_config_fingerprint": training_fingerprint,
        "split": args.split,
        "resolution": args.imgsz,
        "images": len(records),
        "predictions": predictions,
    })
    output = Path(args.output or f"reports/metrics_{args.split}_{args.imgsz}.json")
    detailed = {
        "created_utc": created,
        "model_version": version,
        "split_version": manifest["split_version"],
        "training_config_fingerprint": training_fingerprint,
        "holdout_country": manifest["holdout_country"],
        "resolution": args.imgsz,
        "hardware": hardware_info(),
        "git_revision": git_revision(),
        "threshold": threshold,
        "budget_fp_per_100": args.budget_fp_per_100,
        **detailed_metrics,
        "predictions_file": safe_report_path(prediction_output),
    }
    write_json(output, detailed)
    if args.split == "val":
        detailed["split_version"] = manifest["split_version"]
        detailed["model_version"] = version
        detailed["resolution"] = args.imgsz
        threshold_file = Path(f"reports/validation_threshold_{args.imgsz}.json")
        write_json(threshold_file, detailed)
        print(f"Validation threshold report: {threshold_file}")
    else:
        validation_rate = val_threshold.get("pothole_false_detections_per_100_images")
        api_report = build_flat_evaluation_artifact(
            held_out_country=manifest["holdout_country"],
            resolution=args.imgsz,
            threshold=confidence_threshold,
            validation_false_detections_per_100=validation_rate,
            test_metrics=detailed_metrics,
            model_version_id=version,
            split_version=manifest["split_version"],
            training_config_fingerprint=training_fingerprint,
            hardware=hardware_summary(),
        )
        per_resolution_path = Path(f"reports/evaluation_{args.imgsz}.json")
        resolution_results = {}
        for resolution in (640, 960):
            path = Path(f"reports/evaluation_{resolution}.json")
            if path.is_file() and resolution != args.imgsz:
                compatible_report = load_compatible_evaluation(
                    path,
                    Path("reports"),
                    resolution,
                    manifest["split_version"],
                    manifest["holdout_country"],
                    training_fingerprint,
                )
                if compatible_report is not None:
                    resolution_results[str(resolution)] = compatible_report
        resolution_results[str(args.imgsz)] = api_report
        resolution_comparison = [
            resolution_comparison_row(result)
            for _resolution, result in sorted(resolution_results.items(), key=lambda item: int(item[0]))
        ]
        for resolution, result in resolution_results.items():
            result["resolution_comparison"] = resolution_comparison
            write_json(Path(f"reports/evaluation_{resolution}.json"), result)
        # The stable API report summarizes the 640 baseline when both runs exist;
        # otherwise it exposes the single completed resolution.
        active_report = resolution_results.get("640", api_report).copy()
        active_report["resolution_comparison"] = resolution_comparison
        write_json(Path("reports/evaluation.json"), active_report)
        comparison = {
            "available": False,
            "held_out_country": manifest["holdout_country"],
            "split_version": manifest["split_version"],
            "resolutions": resolution_results,
            "comparison": None,
        }
        if all(str(resolution) in resolution_results for resolution in (640, 960)):
            first, second = resolution_results["640"], resolution_results["960"]
            compatible = first.get("split_version") == second.get("split_version") and first.get("held_out_country") == second.get("held_out_country")
            if compatible:
                detailed_by_resolution = {}
                for resolution in (640, 960):
                    detail_path = Path(f"reports/metrics_test_{resolution}.json")
                    detail = load_compatible_metric_detail(detail_path, resolution_results[str(resolution)], resolution)
                    if detail is not None:
                        detailed_by_resolution[str(resolution)] = detail
                delta = lambda key: (second.get(key) - first.get(key)) if isinstance(first.get(key), (int, float)) and isinstance(second.get(key), (int, float)) else None
                small_delta = large_delta = None
                if all(str(resolution) in detailed_by_resolution for resolution in (640, 960)):
                    small_delta = delta_from_nested(
                        detailed_by_resolution["960"], detailed_by_resolution["640"], ("pothole_size_strata", "recall", "small")
                    )
                    large_delta = delta_from_nested(
                        detailed_by_resolution["960"], detailed_by_resolution["640"], ("pothole_size_strata", "recall", "large")
                    )
                comparison["available"] = True
                comparison["comparison"] = {
                    "pothole_recall_delta_960_minus_640": delta("pothole_recall"),
                    "map_50_95_delta_960_minus_640": delta("map_50_95"),
                    "holdout_false_detections_per_100_delta_960_minus_640": delta("holdout_false_detections_per_100"),
                    "latency_p50_ms_delta_960_minus_640": delta("latency_p50_ms"),
                    "latency_p95_ms_delta_960_minus_640": delta("latency_p95_ms"),
                    "small_pothole_recall_delta_960_minus_640": small_delta,
                    "large_pothole_recall_delta_960_minus_640": large_delta,
                }
        write_json(Path("reports/evaluation_comparison.json"), comparison)
        print(f"Per-resolution report: {per_resolution_path}; comparison summary: reports/evaluation_comparison.json")
    print(json.dumps({"metrics": output.as_posix(), "predictions": prediction_output.as_posix(), "threshold": threshold, "holdout_country": manifest["holdout_country"], "split": args.split}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
