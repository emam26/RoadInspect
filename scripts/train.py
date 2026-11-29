"""Run a reproducible matched Ultralytics YOLO training configuration."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from provenance import canonical_fingerprint, sha256_file
from roadinspect_data import CLASS_NAMES, CLASS_CODES, write_json


COMMON_DEFAULTS = {
    "epochs": 50,
    "batch": 8,
    "optimizer": "SGD",
    "lr0": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "patience": 50,
    "workers": 0,
    "seed": 2026,
    "deterministic": True,
}


def git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": platform.platform(), "processor": platform.processor() or None, "python": platform.python_version()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
        else:
            info["gpu"] = None
    except ImportError:
        info["torch"] = None
        info["cuda_available"] = False
        info["gpu"] = None
    return info


def write_training_yaml(dataset_yaml: Path, out_path: Path) -> dict[str, Any]:
    """Create a train/val-only YAML so training cannot consume the held-out split."""
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required; install runtime dependencies with `python -m pip install ultralytics pyyaml pillow`") from error
    config = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    required = {"path", "train", "val", "names"}
    if not required.issubset(config):
        raise ValueError(f"dataset YAML must include {sorted(required)}")
    names = config["names"]
    if isinstance(names, dict):
        names = [names[str(i)] if str(i) in names else names[i] for i in range(len(CLASS_NAMES))]
    if list(names) != list(CLASS_NAMES):
        raise ValueError(f"dataset class order must be {list(CLASS_NAMES)}, got {names}")
    train_config = {key: config[key] for key in ("path", "train", "val", "names")}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(train_config, sort_keys=False), encoding="utf-8")
    return train_config


def validate_split_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError("unsupported split manifest format")
    holdout = manifest.get("holdout_country")
    seen_groups: dict[str, set[str]] = {}
    seen_hashes: dict[str, set[str]] = {}
    train_countries = set()
    for row in manifest.get("images", []):
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError(f"invalid split for {row.get('source_image')}: {row.get('split')}")
        if row["split"] == "test" and row["country"] != holdout:
            raise ValueError("test split contains a non-holdout country")
        if row["split"] in {"train", "val"} and row["country"] == holdout:
            raise ValueError("holdout country leaked into training or validation")
        if row["split"] in {"train", "val"}:
            train_countries.add(row["country"])
        seen_groups.setdefault(row["group_id"], set()).add(row["split"])
        seen_hashes.setdefault(row["sha256"], set()).add(row["split"])
    conflicts = {key: value for key, value in seen_groups.items() if len(value) > 1}
    if conflicts:
        raise ValueError(f"group leakage detected: {len(conflicts)} groups span multiple splits")
    hash_conflicts = {key: value for key, value in seen_hashes.items() if len(value) > 1}
    if hash_conflicts:
        raise ValueError(f"exact-image leakage detected: {len(hash_conflicts)} SHA-256 hashes span multiple splits")
    if not manifest.get("images"):
        raise ValueError("split manifest is empty")
    if not train_countries:
        raise ValueError("split manifest has no training countries")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-yaml", default="data/processed/rdd2022/dataset.yaml")
    parser.add_argument("--manifest", default="data/processed/rdd2022_split_v1.json")
    parser.add_argument("--model", default="yolo11n.pt", help="pretrained small detector or local compatible checkpoint")
    parser.add_argument("--imgsz", type=int, choices=(640, 960), required=True)
    parser.add_argument("--epochs", type=int, default=COMMON_DEFAULTS["epochs"])
    parser.add_argument("--batch", type=int, default=COMMON_DEFAULTS["batch"])
    parser.add_argument("--seed", type=int, default=COMMON_DEFAULTS["seed"])
    parser.add_argument("--device", default="auto", help="auto, cpu, or an Ultralytics device string such as 0")
    parser.add_argument("--workers", type=int, default=COMMON_DEFAULTS["workers"])
    parser.add_argument("--project", default="data/processed/training_runs")
    parser.add_argument("--weights-out", default=None, help="defaults to data/models/rdd2022_yolo11n_<imgsz>.pt")
    args = parser.parse_args()

    dataset_yaml = Path(args.dataset_yaml).resolve()
    manifest_path = Path(args.manifest).resolve()
    if not dataset_yaml.is_file() or not manifest_path.is_file():
        raise SystemExit("dataset.yaml and frozen split manifest are required; run inventory, freeze-split, and convert first")
    manifest = validate_split_manifest(manifest_path)
    if sum(1 for row in manifest["images"] if row["split"] == "val" and any(obj["class_id"] == 3 for obj in row["objects"])) < 1:
        raise SystemExit("validation has zero pothole-positive images; regenerate the split with more validation positives before training")
    config_file = dataset_yaml.parent / f"train_only_{manifest['split_version']}.yaml"
    write_training_yaml(dataset_yaml, config_file)
    try:
        from ultralytics import YOLO
        import ultralytics
    except ImportError as error:
        raise SystemExit("Ultralytics is required. Install dependencies with `python -m pip install ultralytics pyyaml pillow`.") from error

    project = Path(args.project).resolve()
    name = f"rdd2022_yolo11n_{args.imgsz}_seed{args.seed}"
    run_dir = project / name
    if run_dir.exists():
        raise SystemExit(f"run directory already exists; choose another project/name to avoid overwriting: {run_dir}")
    weights_out = Path(args.weights_out) if args.weights_out else Path(f"data/models/rdd2022_yolo11n_{args.imgsz}.pt")
    if weights_out.exists():
        raise SystemExit(f"refusing to overwrite existing weights: {weights_out}")
    device: Any = args.device
    if args.device == "auto":
        import torch

        device = 0 if torch.cuda.is_available() else "cpu"
    train_args = {
        "data": str(config_file),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "optimizer": COMMON_DEFAULTS["optimizer"],
        "lr0": COMMON_DEFAULTS["lr0"],
        "momentum": COMMON_DEFAULTS["momentum"],
        "weight_decay": COMMON_DEFAULTS["weight_decay"],
        "patience": COMMON_DEFAULTS["patience"],
        "workers": args.workers,
        "seed": args.seed,
        "deterministic": COMMON_DEFAULTS["deterministic"],
        "device": device,
        "project": str(project),
        "name": name,
        "exist_ok": False,
        "plots": True,
        "save": True,
        "verbose": True,
    }
    start = datetime.now(timezone.utc)
    model = YOLO(args.model)
    base_checkpoint = Path(getattr(model, "ckpt_path", None) or args.model)
    if not base_checkpoint.is_file():
        raise SystemExit(f"cannot fingerprint pretrained base checkpoint: {base_checkpoint}")
    base_checkpoint_sha = sha256_file(base_checkpoint)
    train_script_sha = sha256_file(Path(__file__).resolve())
    train_yaml_sha = sha256_file(config_file)
    hardware = hardware_info()
    shared_training_args = {
        key: value
        for key, value in train_args.items()
        if key not in {"imgsz", "data", "project", "name", "exist_ok"}
    }
    training_config = {
        "base_checkpoint_sha256": base_checkpoint_sha,
        "train_script_sha256": train_script_sha,
        "train_only_yaml_sha256": train_yaml_sha,
        "shared_training_args": shared_training_args,
        "ultralytics_version": ultralytics.__version__,
        "hardware": hardware,
    }
    training_config_fingerprint = canonical_fingerprint(training_config)
    result = model.train(**train_args)
    end = datetime.now(timezone.utc)
    best_path = Path(getattr(result, "save_dir", run_dir)) / "weights" / "best.pt"
    if not best_path.is_file():
        candidate = run_dir / "weights" / "best.pt"
        if candidate.is_file():
            best_path = candidate
        else:
            raise SystemExit(f"training completed without a best checkpoint at expected path: {best_path}")
    weights_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, weights_out)
    weights_sha = hashlib.sha256(weights_out.read_bytes()).hexdigest()
    try:
        checkpoint_rel = weights_out.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        checkpoint_rel = None
    training_report = {
        "created_utc": start.isoformat(),
        "finished_utc": end.isoformat(),
        "duration_seconds": (end - start).total_seconds(),
        "model_version": f"{weights_out.stem}@sha256:{weights_sha[:12]}",
        "resolution": args.imgsz,
        "checkpoint": checkpoint_rel,
        "checkpoint_filename": weights_out.name,
        "checkpoint_sha256": weights_sha,
        "base_model": Path(args.model).name,
        "base_model_sha256": base_checkpoint_sha,
        "train_script_sha256": train_script_sha,
        "train_only_yaml_sha256": train_yaml_sha,
        "training_config": training_config,
        "training_config_fingerprint": training_config_fingerprint,
        "ultralytics_version": ultralytics.__version__,
        "git_revision": git_revision(),
        "split_version": manifest["split_version"],
        "holdout_country": manifest["holdout_country"],
        "classes": [{"id": i, "code": code, "name": CLASS_NAMES[i]} for i, code in enumerate(CLASS_CODES)],
        "training_arguments": {
            key: train_args[key]
            for key in ("imgsz", "epochs", "batch", "optimizer", "lr0", "momentum", "weight_decay", "patience", "workers", "seed", "deterministic", "device")
        },
        "hardware": hardware,
        "training_run_name": name,
    }
    report_path = Path("reports") / f"training_{args.imgsz}_{weights_sha[:12]}.json"
    write_json(report_path, training_report)
    print(json.dumps(training_report, indent=2))
    print(f"Best weights: {weights_out}; share-safe training report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
