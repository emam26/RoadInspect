"""Measure full API upload/inference latency under bounded concurrent load."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import platform
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from provenance import evaluation_matches_training, find_training_report, load_compatible_evaluation
from roadinspect_data import write_json


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    # Nearest-rank percentile, with one-based rank as commonly used in load reports.
    rank = max(1, min(len(ordered), int((p * len(ordered) + 0.999999))))
    return ordered[rank - 1]


def multipart_body(field_name: str, file_path: Path) -> tuple[bytes, str]:
    boundary = f"roadinspect-{uuid.uuid4().hex}"
    content_type = "image/png" if file_path.suffix.casefold() == ".png" else "image/jpeg"
    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{file_path.name}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8")
    footer = f"\r\n--{boundary}--\r\n".encode("utf-8")
    return header + file_path.read_bytes() + footer, f"multipart/form-data; boundary={boundary}"


def post_one(index: int, url: str, image: Path, timeout: float) -> dict[str, Any]:
    body, content_type = multipart_body("file", image)
    request = urllib.request.Request(url, data=body, headers={"Content-Type": content_type}, method="POST")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
            status = response.status
        elapsed = (time.perf_counter() - start) * 1000.0
        parsed = json.loads(payload.decode("utf-8")) if payload else {}
        return {"index": index, "status": status, "latency_ms": elapsed, "model_version": parsed.get("model_version"), "error": None}
    except urllib.error.HTTPError as error:
        elapsed = (time.perf_counter() - start) * 1000.0
        return {"index": index, "status": error.code, "latency_ms": elapsed, "model_version": None, "error": f"HTTP {error.code}"}
    except Exception as error:
        elapsed = (time.perf_counter() - start) * 1000.0
        return {"index": index, "status": None, "latency_ms": elapsed, "model_version": None, "error": type(error).__name__}


def client_hardware() -> dict[str, Any]:
    return {"platform": platform.platform(), "processor": platform.processor() or None, "python": platform.python_version()}


def read_api_health(upload_url: str, timeout: float) -> dict[str, Any] | None:
    parsed = urllib.parse.urlsplit(upload_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/inspections"):
        path = path[: -len("/inspections")] + "/health"
    else:
        path = "/api/v1/health"
    health_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
    try:
        with urllib.request.urlopen(health_url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return {
            "status": payload.get("status"),
            "model_loaded": payload.get("model_loaded"),
            "model_version": payload.get("model_version"),
            "hardware": payload.get("hardware"),
        }
    except Exception:
        return None


def has_one_model_version(requests: list[dict[str, Any]], expected_version: str | None = None) -> bool:
    versions = {row.get("model_version") for row in requests}
    if not requests or len(versions) != 1 or None in versions:
        return False
    return expected_version is None or next(iter(versions)) == expected_version


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/api/v1/inspections")
    parser.add_argument("--images", nargs="+", required=True, help="one or more JPEG/PNG files; requests rotate across them")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output", default="reports/api_latency.json")
    parser.add_argument("--resolution", type=int, choices=(640, 960), required=True, help="resolution used by the loaded API model")
    parser.add_argument("--evaluation-report", default=None, help="optional explicit held-out result file; defaults to reports/evaluation_<resolution>.json")
    parser.add_argument("--training-report", default=None, help="optional explicit training provenance JSON")
    parser.add_argument("--manifest", default="data/processed/rdd2022_split_v1.json", help="frozen split manifest used to verify report provenance")
    args = parser.parse_args()
    evaluation_path = Path(args.evaluation_report or f"reports/evaluation_{args.resolution}.json")
    health = read_api_health(args.url, args.timeout)
    if health and health.get("model_loaded") is False:
        raise SystemExit("API health reports that no road-damage checkpoint is loaded")
    expected_evaluation = json.loads(evaluation_path.read_text(encoding="utf-8")) if evaluation_path.is_file() else {}
    expected_manifest = {}
    manifest_path = Path(args.manifest)
    if manifest_path.is_file():
        expected_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evaluation_compatible = False
    training_report = None
    compatibility_note = "missing evaluation report or frozen split manifest"
    try:
        if expected_evaluation and expected_manifest:
            if expected_evaluation.get("resolution") != args.resolution:
                raise ValueError("evaluation report resolution does not match --resolution")
            if expected_evaluation.get("split_version") != expected_manifest.get("split_version"):
                raise ValueError("evaluation report belongs to a different frozen split")
            if expected_evaluation.get("held_out_country") != expected_manifest.get("holdout_country"):
                raise ValueError("evaluation report held-out country does not match the frozen split")
            if health and health.get("model_version") and health["model_version"] != expected_evaluation.get("model_version"):
                raise ValueError("loaded API checkpoint does not match the evaluation report")
            training_report = find_training_report(
                Path("reports"),
                args.resolution,
                expected_evaluation.get("model_version"),
                expected_manifest["split_version"],
                expected_manifest["holdout_country"],
                Path(args.training_report) if args.training_report else None,
            )
            evaluation_compatible = evaluation_matches_training(
                expected_evaluation,
                training_report,
                args.resolution,
                expected_manifest["split_version"],
                expected_manifest["holdout_country"],
            )
            compatibility_note = "verified against checkpoint, resolution, training configuration, and split"
            if not evaluation_compatible:
                raise ValueError("evaluation report does not match its training provenance")
    except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError) as error:
        compatibility_note = str(error)
        evaluation_compatible = False
    images = [Path(item).resolve() for item in args.images]
    if args.requests < 1 or args.concurrency < 1:
        raise SystemExit("--requests and --concurrency must be positive")
    for image in images:
        if not image.is_file() or image.suffix.casefold() not in {".jpg", ".jpeg", ".png"}:
            raise SystemExit(f"invalid or missing JPEG/PNG file: {image}")
        with Image.open(image) as decoded:
            decoded.verify()
    resolutions = []
    for image in images:
        with Image.open(image) as decoded:
            resolutions.append(decoded.size)
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [
            executor.submit(post_one, index, args.url, images[index % len(images)], args.timeout)
            for index in range(args.requests)
        ]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]
    wall_seconds = time.perf_counter() - start
    results.sort(key=lambda row: row["index"])
    successful = [row for row in results if row["status"] is not None and 200 <= row["status"] < 300]
    latencies = [row["latency_ms"] for row in successful]
    model_versions = sorted({row["model_version"] for row in successful if row.get("model_version")})
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint_path": urllib.parse.urlsplit(args.url).path,
        "request_count": args.requests,
        "success_count": len(successful),
        "failure_count": args.requests - len(successful),
        "concurrency": args.concurrency,
        "model_resolution": args.resolution,
        "model_version": model_versions[0] if len(model_versions) == 1 and all(row.get("model_version") == model_versions[0] for row in successful) else None,
        "split_version": expected_evaluation.get("split_version") if evaluation_compatible else None,
        "timeout_seconds": args.timeout,
        "wall_seconds": wall_seconds,
        "throughput_requests_per_second": len(successful) / wall_seconds if wall_seconds else None,
        "latency_percentile_method": "nearest rank",
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
        "latency_min_ms": min(latencies) if latencies else None,
        "latency_max_ms": max(latencies) if latencies else None,
        "median_ms": statistics.median(latencies) if latencies else None,
        "input_file_count": len(images),
        "input_resolutions": [list(size) for size in resolutions],
        "model_versions_reported_by_api": model_versions,
        "model_version_consistent": has_one_model_version(successful),
        "model_version_missing_count": sum(1 for row in successful if not row.get("model_version")),
        "mixed_model_versions": model_versions if len(model_versions) > 1 else [],
        "evaluation_compatibility": {"verified": evaluation_compatible, "note": compatibility_note},
        "api_health": health,
        "server_hardware": health.get("hardware") if health else None,
        "server_hardware_note": None if health and health.get("hardware") else "API health endpoint did not report server hardware; client hardware is recorded separately.",
        "client_hardware": client_hardware(),
        "errors": [row["error"] for row in results if row.get("error")][:20],
        "raw_requests": results,
    }
    output = Path(args.output)
    write_json(output, report)
    if len(successful) != args.requests:
        print(f"WARNING: {args.requests - len(successful)} requests failed; p50/p95 summarize successful requests only")
    if latencies:
        print(f"API latency p50={report['latency_p50_ms']:.2f} ms, p95={report['latency_p95_ms']:.2f} ms ({len(successful)}/{args.requests} successful, concurrency={args.concurrency})")
    else:
        print("No successful requests; no latency percentiles reported.")
    print(f"Detailed latency report: {output}")

    one_consistent_version = len(successful) == args.requests and has_one_model_version(successful)
    merge_ready = bool(
        evaluation_compatible
        and one_consistent_version
        and expected_evaluation.get("available") is True
        and has_one_model_version(successful, expected_evaluation.get("model_version"))
    )
    if merge_ready:
        evaluation = dict(expected_evaluation)
        evaluation["latency_p50_ms"] = report["latency_p50_ms"]
        evaluation["latency_p95_ms"] = report["latency_p95_ms"]
        evaluation["latency_hardware"] = health.get("hardware") if health else None
        evaluation["latency_request_count"] = args.requests
        evaluation["latency_concurrency"] = args.concurrency

        resolution_results: dict[str, dict[str, Any]] = {}
        for resolution in (640, 960):
            path = Path(f"reports/evaluation_{resolution}.json")
            if resolution == args.resolution:
                resolution_results[str(resolution)] = evaluation
            else:
                compatible = load_compatible_evaluation(
                    path,
                    Path("reports"),
                    resolution,
                    expected_manifest["split_version"],
                    expected_manifest["holdout_country"],
                    training_report["training_config_fingerprint"],
                )
                if compatible is not None:
                    resolution_results[str(resolution)] = compatible

        rows = [comparison_row(run) for _, run in sorted(resolution_results.items(), key=lambda item: int(item[0]))]
        for resolution, run in resolution_results.items():
            run["resolution_comparison"] = rows
            write_json(Path(f"reports/evaluation_{resolution}.json"), run)
        active = resolution_results.get("640", evaluation).copy()
        active["resolution_comparison"] = rows
        write_json(Path("reports/evaluation.json"), active)

        comparison: dict[str, Any] = {
            "available": False,
            "held_out_country": expected_manifest["holdout_country"],
            "split_version": expected_manifest["split_version"],
            "resolutions": resolution_results,
            "resolution_comparison": rows,
            "comparison": None,
        }
        first, second = resolution_results.get("640"), resolution_results.get("960")
        if first and second:
            comparison["available"] = True
            recall_640 = compatible_size_recall(640, first) or {}
            recall_960 = compatible_size_recall(960, second) or {}
            comparison["comparison"] = {
                "pothole_recall_delta_960_minus_640": numeric_delta(second, first, "pothole_recall"),
                "map_50_95_delta_960_minus_640": numeric_delta(second, first, "map_50_95"),
                "holdout_false_detections_per_100_delta_960_minus_640": numeric_delta(second, first, "holdout_false_detections_per_100"),
                "latency_p50_ms_delta_960_minus_640": numeric_delta(second, first, "latency_p50_ms"),
                "latency_p95_ms_delta_960_minus_640": numeric_delta(second, first, "latency_p95_ms"),
                "small_pothole_recall_delta_960_minus_640": numeric_delta({"v": recall_960.get("small")}, {"v": recall_640.get("small")}, "v"),
                "large_pothole_recall_delta_960_minus_640": numeric_delta({"v": recall_960.get("large")}, {"v": recall_640.get("large")}, "v"),
            }
        write_json(Path("reports/evaluation_comparison.json"), comparison)
        print(f"Merged version-verified API latency into {evaluation_path}; comparison uses {len(resolution_results)} compatible resolution report(s).")
    elif evaluation_path.exists():
        if not one_consistent_version:
            report["merge_skipped_reason"] = "successful requests did not all report exactly one identical model version"
            write_json(output, report)
            print("Did not merge latency: successful requests reported mixed or missing model versions.")
        elif evaluation_compatible and not has_one_model_version(successful, expected_evaluation.get("model_version")):
            report["merge_skipped_reason"] = "API model version differs from the evaluated checkpoint"
            write_json(output, report)
            print("Did not merge latency: API model version differs from the evaluated checkpoint.")
        else:
            report["merge_skipped_reason"] = compatibility_note
            write_json(output, report)
            print(f"Did not merge latency into evaluation results: {compatibility_note}")
        if args.evaluation_report is None and not evaluation_compatible:
            write_json(Path("reports/evaluation_comparison.json"), {
                "available": False,
                "held_out_country": None,
                "split_version": None,
                "resolutions": {},
                "resolution_comparison": [],
                "comparison": None,
                "reason": compatibility_note,
            })
    elif len(successful) != args.requests:
        print("Did not merge latency because at least one API request failed.")
    return 0 if successful else 2


def numeric_delta(left: dict[str, Any], right: dict[str, Any], key: str) -> float | None:
    left_value, right_value = left.get(key), right.get(key)
    if isinstance(left_value, (int, float)) and isinstance(right_value, (int, float)):
        return float(left_value - right_value)
    return None


def comparison_row(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "resolution": run["resolution"],
        "model_version": run["model_version"],
        "training_config_fingerprint": run["training_config_fingerprint"],
        "threshold": run["threshold"],
        "validation_false_detections_per_100": run["validation_false_detections_per_100"],
        "holdout_false_detections_per_100": run["holdout_false_detections_per_100"],
        "pothole_recall": run["pothole_recall"],
        "map_50_95": run["map_50_95"],
        "ap_by_class": run["ap_by_class"],
        "latency_p50_ms": run.get("latency_p50_ms"),
        "latency_p95_ms": run.get("latency_p95_ms"),
        "latency_hardware": run.get("latency_hardware"),
        "latency_request_count": run.get("latency_request_count"),
        "latency_concurrency": run.get("latency_concurrency"),
    }


def compatible_size_recall(resolution: int, run: dict[str, Any]) -> dict[str, Any] | None:
    path = Path(f"reports/metrics_test_{resolution}.json")
    if not path.is_file():
        return None
    try:
        detail = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    expected = ("resolution", "model_version", "split_version", "holdout_country", "training_config_fingerprint")
    if any(detail.get(key) != run.get(key) for key in expected):
        return None
    return detail.get("pothole_size_strata", {}).get("recall")


if __name__ == "__main__":
    raise SystemExit(main())
