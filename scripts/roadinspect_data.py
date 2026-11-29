"""RDD2022 inventory, Pascal VOC conversion, grouped split, and self-check tools."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps


CLASS_CODES = ("D00", "D10", "D20", "D40")
CLASS_NAMES = ("Longitudinal Crack", "Transverse Crack", "Alligator Crack", "Pothole")
CLASS_ID = {code: index for index, code in enumerate(CLASS_CODES)}
CLASS_ALIASES = {
    "d00": 0,
    "longitudinal crack": 0,
    "longitudinal cracks": 0,
    "linear crack": 0,
    "d10": 1,
    "transverse crack": 1,
    "transverse cracks": 1,
    "d20": 2,
    "alligator crack": 2,
    "alligator cracks": 2,
    "aligator crack": 2,
    "aligator cracks": 2,
    "d40": 3,
    "pothole": 3,
    "potholes": 3,
}
COUNTRY_ALIASES = (
    ("china_drone", "China"),
    ("china drone", "China"),
    ("china_motorbike", "China"),
    ("china motorbike", "China"),
    ("united_states", "United_States"),
    ("united states", "United_States"),
    ("czech_republic", "Czech"),
    ("czech republic", "Czech"),
    ("czech", "Czech"),
    ("norway", "Norway"),
    ("japan", "Japan"),
    ("india", "India"),
    ("china", "China"),
    ("usa", "United_States"),
)


def _normalized_country(value: str) -> str | None:
    text = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    for alias, country in COUNTRY_ALIASES:
        token = re.sub(r"[^a-z0-9]+", "_", alias.casefold()).strip("_")
        if text == token or text.startswith(token + "_"):
            return country
    return None


def country_for_path(path: Path, root: Path) -> str:
    """Infer a country from folder names first, then the image/XML stem."""
    try:
        relative = path.relative_to(root)
    except ValueError:
        relative = path
    for part in relative.parts[:-1]:
        country = _normalized_country(part)
        if country:
            return country
    country = _normalized_country(path.stem)
    if country:
        return country
    return "Unknown"


def collection_domain_for_path(path: Path, root: Path) -> str | None:
    """Preserve China's drone/motorbike collection domains while holding out China as one country."""
    try:
        relative = path.relative_to(root)
    except ValueError:
        relative = path
    for part in (*relative.parts[:-1], path.stem):
        normalized = re.sub(r"[^a-z0-9]+", "_", part.casefold()).strip("_")
        if normalized.startswith("china_drone"):
            return "drone"
        if normalized.startswith("china_motorbike"):
            return "motorbike"
    return None


def drive_group_id(country: str, image_path: Path, root: Path) -> str:
    """Use an explicit route/capture token when the filename exposes one.

    RDD2022 filename conventions vary by country. Japan-style names commonly
    contain `Japan_001_YYYYMMDD...`; that route token is useful for grouping.
    Otherwise, avoid guessing that adjacent numeric IDs are a capture sequence.
    """
    stem = image_path.stem
    if country == "Japan":
        match = re.search(r"(?i)japan[_-](\d{3})[_-]\d{8,}", stem)
        if match:
            return f"{country}:route:{match.group(1)}"
    relative_parent = image_path.parent.relative_to(root).as_posix()
    return f"{country}:image:{relative_parent}/{stem}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def difference_hash(path: Path) -> int:
    """Return a compact 64-bit dHash used only for near-duplicate auditing."""
    with Image.open(path) as image:
        pixels = list(ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    value = 0
    for y in range(8):
        row = pixels[y * 9 : (y + 1) * 9]
        for x in range(8):
            value = (value << 1) | int(row[x] > row[x + 1])
    return value


def box_to_yolo(
    xmin: float, ymin: float, xmax: float, ymax: float, width: int, height: int
) -> tuple[float, float, float, float]:
    """Convert 1-based inclusive Pascal VOC coordinates to normalized YOLO xywh."""
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if not all(math.isfinite(value) for value in (xmin, ymin, xmax, ymax)):
        raise ValueError("box coordinates must be finite")
    # VOC uses 1-based inclusive extrema; convert to zero-based half-open edges.
    x0, y0, x1, y1 = xmin - 1.0, ymin - 1.0, xmax, ymax
    x0 = max(0.0, min(float(width), x0))
    y0 = max(0.0, min(float(height), y0))
    x1 = max(0.0, min(float(width), x1))
    y1 = max(0.0, min(float(height), y1))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("box is empty or outside the image")
    return xyxy_to_yolo(x0, y0, x1, y1, width, height)


def xyxy_to_yolo(x0: float, y0: float, x1: float, y1: float, width: int, height: int) -> tuple[float, float, float, float]:
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if x1 <= x0 or y1 <= y0:
        raise ValueError("box is empty or outside the image")
    return (
        (x0 + x1) / (2.0 * width),
        (y0 + y1) / (2.0 * height),
        (x1 - x0) / width,
        (y1 - y0) / height,
    )


def transform_bbox_exif(
    x0: float, y0: float, x1: float, y1: float, width: int, height: int, orientation: int
) -> tuple[float, float, float, float, int, int]:
    """Transform half-open pixel edges exactly as EXIF orientation does."""
    def point(x: float, y: float) -> tuple[float, float]:
        transforms = {
            1: (x, y),
            2: (width - x, y),
            3: (width - x, height - y),
            4: (x, height - y),
            5: (y, x),
            6: (height - y, x),
            7: (height - y, width - x),
            8: (y, width - x),
        }
        return transforms.get(orientation, transforms[1])

    corners = [point(x, y) for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
    output_width, output_height = (height, width) if orientation in {5, 6, 7, 8} else (width, height)
    xs, ys = [corner[0] for corner in corners], [corner[1] for corner in corners]
    return min(xs), min(ys), max(xs), max(ys), output_width, output_height


def class_for_label(raw_name: str) -> int | None:
    """Resolve class codes with common punctuation/spelling variants."""
    normalized = raw_name.strip().casefold()
    match = re.match(r"^(d00|d10|d20|d40)(?:\b|\s*[:_-])", normalized)
    if match:
        return CLASS_ID[match.group(1).upper()]
    normalized = re.sub(r"\s+", " ", normalized)
    return CLASS_ALIASES.get(normalized)


def parse_voc(xml_path: Path, image_path: Path) -> dict[str, Any]:
    """Read VOC XML, using decoded image dimensions as the coordinate authority."""
    root = ET.parse(xml_path).getroot()
    with Image.open(image_path) as image:
        raw_width, raw_height = image.size
        try:
            orientation = int(image.getexif().get(274, 1))
        except (TypeError, ValueError):
            orientation = 1
        if orientation not in range(1, 9):
            orientation = 1
    width, height = (raw_height, raw_width) if orientation in {5, 6, 7, 8} else (raw_width, raw_height)
    xml_size = root.find("size")
    try:
        xml_width = int(xml_size.findtext("width")) if xml_size is not None else None
        xml_height = int(xml_size.findtext("height")) if xml_size is not None else None
    except (TypeError, ValueError):
        xml_width = xml_height = None
    objects: list[dict[str, Any]] = []
    ignored: Counter[str] = Counter()
    malformed = 0
    clipped_boxes = 0
    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip()
        class_id = class_for_label(raw_name)
        if class_id is None:
            ignored[raw_name or "<empty>"] += 1
            continue
        box = obj.find("bndbox")
        if box is None:
            malformed += 1
            continue
        try:
            coords = [float(box.findtext(name) or "nan") for name in ("xmin", "ymin", "xmax", "ymax")]
            if coords[0] < 1 or coords[1] < 1 or coords[2] > raw_width or coords[3] > raw_height:
                clipped_boxes += 1
            box_to_yolo(*coords, raw_width, raw_height)
        except (TypeError, ValueError):
            malformed += 1
            continue
        # Store integer-clipped pixel edges alongside the normalized label so
        # the same frozen manifest supports overlays and evaluation.
        x0 = max(0.0, min(float(raw_width), coords[0] - 1.0))
        y0 = max(0.0, min(float(raw_height), coords[1] - 1.0))
        x1 = max(0.0, min(float(raw_width), coords[2]))
        y1 = max(0.0, min(float(raw_height), coords[3]))
        x0, y0, x1, y1, _width, _height = transform_bbox_exif(x0, y0, x1, y1, raw_width, raw_height, orientation)
        yolo = xyxy_to_yolo(x0, y0, x1, y1, width, height)
        objects.append(
            {
                "class_id": class_id,
                "class_code": CLASS_CODES[class_id],
                "bbox_xyxy": [int(x0), int(y0), int(x1), int(y1)],
                "yolo_xywh": [round(value, 8) for value in yolo],
            }
        )
    return {
        "width": width,
        "height": height,
        "raw_width": raw_width,
        "raw_height": raw_height,
        "exif_orientation": orientation,
        "xml_width": xml_width,
        "xml_height": xml_height,
        "dimension_mismatch": bool(xml_width and xml_height and (xml_width != raw_width or xml_height != raw_height)),
        "objects": objects,
        "ignored_labels": dict(ignored),
        "malformed_boxes": malformed,
        "clipped_boxes": clipped_boxes,
    }


def _resolve_image(xml_path: Path, xml_root: ET.Element, root: Path, image_index: dict[str, list[Path]]) -> Path | None:
    filename = (xml_root.findtext("filename") or "").strip()
    candidates = []
    if filename:
        candidates.extend((xml_path.parent / Path(filename).name, root / filename))
        basename = Path(filename).name.casefold()
    else:
        basename = ""
    for extension in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        if not basename:
            matches = image_index.get((xml_path.stem + extension).casefold(), [])
            if matches:
                return matches[0]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if basename:
        matches = image_index.get(basename, [])
        if matches:
            same_parent = [p for p in matches if p.parent == xml_path.parent]
            return (same_parent or matches)[0]
    matches = image_index.get(xml_path.stem.casefold() + ".jpg", [])
    if matches:
        same_parent = [p for p in matches if p.parent == xml_path.parent]
        return (same_parent or matches)[0]
    for ext in (".jpeg", ".png"):
        matches = image_index.get(xml_path.stem.casefold() + ext, [])
        if matches:
            return matches[0]
    return None


def scan_dataset(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan annotated examples and return manifest-ready records and summary."""
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"RDD2022 root does not exist: {root}")
    images = [p for p in root.rglob("*") if p.is_file() and p.suffix.casefold() in {".jpg", ".jpeg", ".png"}]
    image_index: dict[str, list[Path]] = defaultdict(list)
    for path in images:
        image_index[path.name.casefold()].append(path.resolve())
    xml_files = sorted(root.rglob("*.xml"), key=lambda p: p.as_posix().casefold())
    records = []
    matched_images: set[Path] = set()
    summary = {
        "root": str(root),
        "xml_files": len(xml_files),
        "image_files": len(images),
        "missing_images": 0,
        "unannotated_images": 0,
        "malformed_boxes": 0,
        "clipped_boxes": 0,
        "malformed_xml": 0,
        "xml_dimension_mismatches": 0,
        "ignored_labels": Counter(),
        "duplicate_xml_for_image": 0,
        "countries": {},
    }
    seen_image_xml: set[Path] = set()
    for xml_path in xml_files:
        try:
            xml_root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            summary["malformed_xml"] += 1
            continue
        image_path = _resolve_image(xml_path, xml_root, root, image_index)
        if image_path is None:
            summary["missing_images"] += 1
            continue
        if image_path in seen_image_xml:
            summary["duplicate_xml_for_image"] += 1
            continue
        seen_image_xml.add(image_path)
        matched_images.add(image_path)
        parsed = parse_voc(xml_path, image_path)
        summary["malformed_boxes"] += parsed["malformed_boxes"]
        summary["clipped_boxes"] += parsed["clipped_boxes"]
        summary["xml_dimension_mismatches"] += int(parsed["dimension_mismatch"])
        summary["ignored_labels"].update(parsed["ignored_labels"])
        country = country_for_path(xml_path, root)
        if country == "Unknown":
            country = country_for_path(image_path, root)
        rel_image = image_path.relative_to(root).as_posix()
        rel_xml = xml_path.resolve().relative_to(root).as_posix()
        uid = hashlib.sha1(rel_image.encode("utf-8")).hexdigest()[:12]
        record = {
            "image_id": uid,
            "source_image": rel_image,
            "source_xml": rel_xml,
            "country": country,
            "collection_domain": collection_domain_for_path(image_path, root),
            "drive_group": drive_group_id(country, image_path, root),
            "width": parsed["width"],
            "height": parsed["height"],
            "raw_width": parsed["raw_width"],
            "raw_height": parsed["raw_height"],
            "exif_orientation": parsed["exif_orientation"],
            "xml_width": parsed["xml_width"],
            "xml_height": parsed["xml_height"],
            "sha256": sha256_file(image_path),
            "annotation_sha256": sha256_file(xml_path),
            "dhash": f"{difference_hash(image_path):016x}",
            "objects": parsed["objects"],
        }
        records.append(record)
    summary["unannotated_images"] = len(set(p.resolve() for p in images) - matched_images)
    summary["ignored_labels"] = dict(summary["ignored_labels"])
    per_country: dict[str, dict[str, Any]] = {}
    for record in records:
        entry = per_country.setdefault(
            record["country"],
            {"images": 0, "images_with_pothole": 0, "instances": dict.fromkeys(CLASS_CODES, 0), "collection_domains": {}},
        )
        entry["images"] += 1
        if record.get("collection_domain"):
            domain = record["collection_domain"]
            entry["collection_domains"][domain] = entry["collection_domains"].get(domain, 0) + 1
        class_counts = Counter(obj["class_code"] for obj in record["objects"])
        for code, count in class_counts.items():
            entry["instances"][code] += count
        if class_counts["D40"]:
            entry["images_with_pothole"] += 1
    summary["countries"] = per_country
    summary["annotated_images"] = len(records)
    summary["pothole_instances"] = sum(v["instances"]["D40"] for v in per_country.values())
    return records, summary


class UnionFind:
    def __init__(self, count: int):
        self.parent = list(range(count))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def audit_duplicate_pairs(records: list[dict[str, Any]], near_distance: int = 2) -> tuple[list[tuple[int, int, str]], list[tuple[int, int, str]]]:
    """Find exact SHA-256 matches and conservative dHash near matches."""
    exact: list[tuple[int, int, str]] = []
    near: list[tuple[int, int, str]] = []
    by_sha: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_sha[record["sha256"]].append(index)
    for digest, indexes in by_sha.items():
        for i in range(1, len(indexes)):
            exact.append((indexes[0], indexes[i], digest))

    # A distance <=2 guarantees at least one unchanged one of three bands.
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    masks = (0x1FFFFF, 0x1FFFFF << 21, 0x3FFFFF << 42)
    shifts = (0, 21, 42)
    for index, record in enumerate(records):
        value = int(record["dhash"], 16)
        candidates: set[int] = set()
        for band, (mask, shift) in enumerate(zip(masks, shifts)):
            key = (band, (value & mask) >> shift)
            candidates.update(buckets[key])
        for other in candidates:
            other_hash = int(records[other]["dhash"], 16)
            if records[index]["sha256"] != records[other]["sha256"] and (value ^ other_hash).bit_count() <= near_distance:
                near.append((other, index, f"distance={(value ^ other_hash).bit_count()}"))
        for band, (mask, shift) in enumerate(zip(masks, shifts)):
            buckets[(band, (value & mask) >> shift)].append(index)
    return exact, near


def _stable_grouping(records: list[dict[str, Any]], exact: list[tuple[int, int, str]], near: list[tuple[int, int, str]]) -> tuple[list[str], list[dict[str, Any]]]:
    union = UnionFind(len(records))
    drive_first: dict[str, int] = {}
    for index, record in enumerate(records):
        group = record["drive_group"]
        if group in drive_first:
            union.union(index, drive_first[group])
        else:
            drive_first[group] = index
    cross_country = []
    for left, right, digest in exact:
        if records[left]["country"] != records[right]["country"]:
            cross_country.append({"type": "exact", "images": [records[left]["source_image"], records[right]["source_image"]], "detail": digest})
        union.union(left, right)
    for left, right, detail in near:
        if records[left]["country"] != records[right]["country"]:
            cross_country.append({"type": "near", "images": [records[left]["source_image"], records[right]["source_image"]], "detail": detail})
        else:
            union.union(left, right)
    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        components[union.find(index)].append(index)
    group_ids = [""] * len(records)
    for indexes in components.values():
        countries = {records[index]["country"] for index in indexes}
        if len(countries) > 1:
            # A cross-country component is not silently split across a country holdout.
            continue
        identifiers = sorted(records[index]["source_image"] for index in indexes)
        payload = "\n".join(identifiers).encode("utf-8")
        group_id = f"{next(iter(countries))}:{hashlib.sha1(payload).hexdigest()[:12]}"
        for index in indexes:
            group_ids[index] = group_id
    return group_ids, cross_country


def make_split(
    records: list[dict[str, Any]],
    holdout_country: str,
    val_fraction: float,
    seed: int,
    min_holdout_potholes: int,
    min_validation_pothole_images: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # Work on fresh record dictionaries so a failed split attempt cannot mutate
    # an earlier frozen manifest or the caller's inventory rows.
    records = [dict(record) for record in records]
    if not (0.05 <= val_fraction <= 0.5):
        raise ValueError("validation fraction must be between 0.05 and 0.50")
    if min_holdout_potholes < 1 or min_validation_pothole_images < 1:
        raise ValueError("minimum holdout potholes and validation pothole images must be positive")
    countries = sorted({record["country"] for record in records})
    canonical_holdout = _normalized_country(holdout_country) or holdout_country
    if canonical_holdout not in countries:
        raise ValueError(f"holdout country {holdout_country!r} not found; available: {', '.join(countries)}")
    exact, near = audit_duplicate_pairs(records)
    group_ids, cross_country = _stable_grouping(records, exact, near)
    if cross_country:
        preview = "; ".join(f"{item['type']}:{item['images'][0]} <> {item['images'][1]}" for item in cross_country[:5])
        raise ValueError(f"found {len(cross_country)} cross-country duplicate candidates; inspect before freezing split: {preview}")
    if any(not group for group in group_ids):
        raise ValueError("could not assign a single-country group ID; inspect cross-country duplicates")
    holdout_records = [r for r in records if r["country"] == canonical_holdout]
    potholes = sum(1 for r in holdout_records for obj in r["objects"] if obj["class_id"] == 3)
    pothole_images = sum(1 for r in holdout_records if any(obj["class_id"] == 3 for obj in r["objects"]))
    if potholes < min_holdout_potholes:
        raise ValueError(
            f"holdout {canonical_holdout} has {potholes} pothole instances in {pothole_images} images, "
            f"below the requested minimum {min_holdout_potholes}; inspect inventory and choose a country/threshold"
        )
    for record, group in zip(records, group_ids):
        record["group_id"] = group
        record["split"] = "test" if record["country"] == canonical_holdout else ""
    by_country: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        if record["country"] != canonical_holdout:
            by_country[record["country"]][record["group_id"]].append(record["image_id"])
    rng = random.Random(seed)
    group_split: dict[str, str] = {}
    train_groups_by_country: dict[str, list[str]] = {}
    for country in sorted(by_country):
        groups = sorted(by_country[country])
        if len(groups) < 2:
            raise ValueError(f"country {country} has only {len(groups)} leakage-safe group(s); cannot make train/validation split")
        rng.shuffle(groups)
        validation_count = max(1, min(len(groups) - 1, round(len(groups) * val_fraction)))
        for group in groups[:validation_count]:
            group_split[group] = "val"
        for group in groups[validation_count:]:
            group_split[group] = "train"
        train_groups_by_country[country] = groups[validation_count:]

    # Make validation useful for threshold selection by moving complete training
    # groups (never individual images) until the configured positive-image floor
    # is met. The floor is checked again before threshold selection.
    group_positive_images: Counter[str] = Counter(
        record["group_id"]
        for record in records
        if record["country"] != canonical_holdout and any(obj["class_id"] == 3 for obj in record["objects"])
    )
    val_pothole_images = sum(
        1
        for record in records
        if record["country"] != canonical_holdout
        and group_split[record["group_id"]] == "val"
        and any(obj["class_id"] == 3 for obj in record["objects"])
    )
    if val_pothole_images < min_validation_pothole_images:
        candidates = []
        for country, groups in train_groups_by_country.items():
            for group in groups:
                positive_images = group_positive_images.get(group, 0)
                if positive_images:
                    candidates.append((positive_images, country, group))
        rng.shuffle(candidates)
        candidates.sort(key=lambda item: item[0], reverse=True)
        for positive_images, country, group in candidates:
            if val_pothole_images >= min_validation_pothole_images:
                break
            if sum(1 for g in by_country[country] if group_split[g] == "train") <= 1:
                continue
            group_split[group] = "val"
            val_pothole_images += positive_images
        if val_pothole_images < min_validation_pothole_images:
            total_non_holdout_pothole_images = sum(
                1
                for record in records
                if record["country"] != canonical_holdout and any(obj["class_id"] == 3 for obj in record["objects"])
            )
            raise ValueError(
                f"validation has {val_pothole_images} pothole-positive images, below the requested minimum "
                f"{min_validation_pothole_images}; the non-holdout data has {total_non_holdout_pothole_images}. "
                "Inspect inventory or choose a different validation floor before freezing."
            )
    for record in records:
        if record["split"] != "test":
            record["split"] = group_split[record["group_id"]]
    cross_split = []
    group_splits: dict[str, set[str]] = defaultdict(set)
    sha_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        group_splits[record["group_id"]].add(record["split"])
        sha_splits[record["sha256"]].add(record["split"])
    for group, splits in group_splits.items():
        if len(splits) > 1:
            cross_split.append({"type": "group", "id": group, "splits": sorted(splits)})
    for digest, splits in sha_splits.items():
        if len(splits) > 1:
            cross_split.append({"type": "exact_sha256", "id": digest, "splits": sorted(splits)})
    if cross_split:
        raise ValueError(f"split leakage audit failed: {len(cross_split)} group/hash conflicts")
    counts = {}
    for split in ("train", "val", "test"):
        selected = [r for r in records if r["split"] == split]
        counts[split] = {
            "images": len(selected),
            "countries": dict(Counter(r["country"] for r in selected)),
            "collection_domains": dict(Counter(r["collection_domain"] for r in selected if r.get("collection_domain"))),
            "instances": dict(Counter(obj["class_code"] for r in selected for obj in r["objects"])),
        }
    manifest = {
        "format_version": 1,
        "split_version": split_fingerprint(records, canonical_holdout, seed, val_fraction),
        "seed": seed,
        "validation_fraction": val_fraction,
        "holdout_country": canonical_holdout,
        "minimum_holdout_pothole_instances": min_holdout_potholes,
        "minimum_validation_pothole_images": min_validation_pothole_images,
        "holdout_pothole_instances": potholes,
        "holdout_pothole_images": pothole_images,
        "validation_pothole_images": val_pothole_images,
        "classes": [{"id": i, "code": code, "name": CLASS_NAMES[i]} for i, code in enumerate(CLASS_CODES)],
        "duplicate_audit": {
            "exact_pairs": len(exact),
            "near_pairs_dhash_distance_le_2": len(near),
            "cross_country_candidates": len(cross_country),
            "cross_split_groups_or_hashes": len(cross_split),
            "near_hash_method": "64-bit dHash, candidate distance <= 2; same-country candidates grouped before splitting",
        },
        "counts": counts,
        "images": records,
    }
    return records, manifest


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def split_fingerprint(records: list[dict[str, Any]], holdout_country: str, seed: int, val_fraction: float) -> str:
    """Fingerprint annotations, grouping, geographic holdout, and split assignment."""
    canonical = {
        "format_version": 1,
        "holdout_country": holdout_country,
        "seed": seed,
        "validation_fraction": val_fraction,
        "images": [
            {
                "image_id": record["image_id"],
                "source_image": record["source_image"],
                "source_xml": record["source_xml"],
                "image_sha256": record["sha256"],
                "annotation_sha256": record["annotation_sha256"],
                "country": record["country"],
                "collection_domain": record.get("collection_domain"),
                "drive_group": record["drive_group"],
                "group_id": record["group_id"],
                "split": record["split"],
                "objects": record["objects"],
            }
            for record in sorted(records, key=lambda row: row["image_id"])
        ],
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def inventory_command(args: argparse.Namespace) -> int:
    records, summary = scan_dataset(Path(args.root))
    out = Path(args.out)
    write_json(out, summary)
    print(json.dumps(summary, indent=2))
    print(f"Inventory written to {out}")
    if not records:
        print("No annotated images found; inspect the extracted archive layout.", file=sys.stderr)
        return 2
    return 0


def freeze_command(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite frozen split {out}; archive it and choose a new manifest path explicitly")
    records, summary = scan_dataset(Path(args.root))
    _, manifest = make_split(
        records,
        args.holdout_country,
        args.val_fraction,
        args.seed,
        args.min_holdout_potholes,
        args.min_validation_pothole_images,
    )
    manifest["data_root"] = str(Path(args.root).resolve())
    manifest["inventory_summary"] = summary
    write_json(out, manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "images" and k != "inventory_summary"}, indent=2))
    print(f"Frozen split manifest written to {out}")
    return 0


def _safe_image_name(record: dict[str, Any], source: Path) -> str:
    suffix = source.suffix.casefold()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        suffix = ".jpg"
    country = re.sub(r"[^A-Za-z0-9_-]+", "_", record["country"])
    return f"{country}_{record['image_id']}{suffix}"


def _render_overlay(source: Path, record: dict[str, Any], target: Path) -> None:
    colors = ((235, 70, 70), (70, 170, 255), (245, 180, 40), (80, 210, 115))
    with Image.open(source) as image:
        canvas = ImageOps.exif_transpose(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for obj in record["objects"]:
        x0, y0, x1, y1 = obj["bbox_xyxy"]
        color = colors[obj["class_id"]]
        draw.rectangle((x0, y0, max(x0, x1 - 1), max(y0, y1 - 1)), outline=color, width=max(2, min(canvas.size) // 400))
        draw.text((x0, max(0, y0 - 12)), obj["class_code"], fill=color)
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, quality=90)


def convert_command(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(manifest.get("data_root") or args.root).resolve()
    out_root = Path(args.out).resolve()
    if out_root.exists() and any(out_root.iterdir()):
        raise FileExistsError(f"refusing to mix with existing converted output {out_root}; choose a new output directory or remove it first")
    records = manifest["images"]
    counts = Counter()
    for record in records:
        source = root / record["source_image"]
        if not source.is_file():
            raise FileNotFoundError(f"source image from frozen manifest is missing: {source}")
        # Refuse silent source changes after split freeze.
        current_hash = sha256_file(source)
        if current_hash != record["sha256"]:
            raise ValueError(f"image bytes changed since split freeze: {record['source_image']}")
        annotation = root / record["source_xml"]
        if not annotation.is_file() or sha256_file(annotation) != record["annotation_sha256"]:
            raise ValueError(f"annotation bytes changed since split freeze: {record['source_xml']}")
        filename = _safe_image_name(record, source)
        image_target = out_root / "images" / record["split"] / filename
        label_target = out_root / "labels" / record["split"] / f"{Path(filename).stem}.txt"
        image_target.parent.mkdir(parents=True, exist_ok=True)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as image:
            normalized = ImageOps.exif_transpose(image).convert("RGB")
            if image_target.suffix.casefold() == ".png":
                normalized.save(image_target, format="PNG", optimize=True)
            else:
                normalized.save(image_target, format="JPEG", quality=95)
        lines = [
            f"{obj['class_id']} " + " ".join(f"{value:.8f}" for value in obj["yolo_xywh"])
            for obj in record["objects"]
        ]
        label_target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts[record["split"]] += 1
        if args.overlays > 0 and counts[record["split"]] <= args.overlays:
            _render_overlay(source, record, out_root.parent / "overlays" / f"{record['image_id']}.jpg")
    yaml = [f"path: {out_root.as_posix()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml.extend(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
    yaml_path = out_root / "dataset.yaml"
    yaml_path.write_text("\n".join(yaml) + "\n", encoding="utf-8")
    # Keep processed paths and conversion version with the already-frozen split.
    print(json.dumps({"images": dict(counts), "dataset_yaml": str(yaml_path), "overlay_dir": str(out_root.parent / "overlays")}, indent=2))
    return 0


def self_check() -> None:
    assert _normalized_country("China_Drone") == "China"
    assert _normalized_country("China_MotorBike") == "China"
    box = box_to_yolo(1, 1, 10, 20, 100, 100)
    expected = (0.05, 0.10, 0.10, 0.20)
    assert all(abs(a - b) < 1e-9 for a, b in zip(box, expected)), (box, expected)
    try:
        box_to_yolo(5, 5, 4, 6, 20, 20)
    except ValueError:
        pass
    else:
        raise AssertionError("inverted VOC box was accepted")

    with __import__("tempfile").TemporaryDirectory() as rotate_temp:
        rotate_root = Path(rotate_temp)
        rotated_image = rotate_root / "rotated.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (100, 60), "gray").save(rotated_image, exif=exif)
        rotated_xml = rotate_root / "rotated.xml"
        rotated_xml.write_text(
            "<annotation><filename>rotated.jpg</filename><size><width>100</width><height>60</height></size>"
            "<object><name>D40</name><bndbox><xmin>11</xmin><ymin>6</ymin><xmax>30</xmax><ymax>25</ymax></bndbox></object></annotation>",
            encoding="utf-8",
        )
        rotated = parse_voc(rotated_xml, rotated_image)
        assert (rotated["width"], rotated["height"]) == (60, 100)
        assert rotated["objects"][0]["bbox_xyxy"] == [35, 10, 55, 30]
        assert all(abs(a - b) < 1e-8 for a, b in zip(rotated["objects"][0]["yolo_xywh"], (0.75, 0.2, 1 / 3, 0.2)))

    with __import__("tempfile").TemporaryDirectory() as temp:
        root = Path(temp)
        for country in ("Japan", "India"):
            folder = root / country
            folder.mkdir()
            for index in range(3):
                image_path = folder / f"{country}_{index:03d}.jpg"
                import random as _random

                generator = _random.Random((0 if country == "Japan" else 3) + index)
                pattern = Image.new("L", (9, 8))
                pattern.putdata([generator.choice((0, 255)) for _ in range(72)])
                image = pattern.resize((900, 800), Image.Resampling.NEAREST).convert("RGB")
                ImageDraw.Draw(image).rectangle((100, 100, 300, 300), outline="white", width=6)
                image.save(image_path)
                xml_path = image_path.with_suffix(".xml")
                xml_path.write_text(
                    f"<annotation><filename>{image_path.name}</filename><size><width>100</width><height>100</height></size>"
                    f"<object><name>D40</name><bndbox><xmin>11</xmin><ymin>11</ymin><xmax>30</xmax><ymax>30</ymax></bndbox></object>"
                    f"<object><name>D20: Aligator Crack</name><bndbox><xmin>40</xmin><ymin>40</ymin><xmax>60</xmax><ymax>60</ymax></bndbox></object>"
                    f"<object><name>UNMAPPED</name><bndbox><xmin>70</xmin><ymin>70</ymin><xmax>80</xmax><ymax>80</ymax></bndbox></object></annotation>",
                    encoding="utf-8",
                )
        records, summary = scan_dataset(root)
        assert summary["annotated_images"] == 6
        assert summary["countries"]["Japan"]["instances"]["D40"] == 3
        assert summary["countries"]["Japan"]["instances"]["D20"] == 3
        assert summary["ignored_labels"]["UNMAPPED"] == 6
        _, manifest = make_split(records, "Japan", 0.25, 7, 3, 1)
        assert manifest["counts"]["test"]["images"] == 3
        assert manifest["counts"]["train"]["images"] + manifest["counts"]["val"]["images"] == 3
        annotation_path = root / records[0]["source_xml"]
        original_xml = annotation_path.read_text(encoding="utf-8")
        modified_xml = original_xml.replace("<xmax>30</xmax>", "<xmax>31</xmax>", 1)
        assert modified_xml != original_xml
        annotation_path.write_text(modified_xml, encoding="utf-8")
        changed_records, _ = scan_dataset(root)
        _, changed_manifest = make_split(changed_records, "Japan", 0.25, 7, 3, 1)
        assert changed_manifest["split_version"] != manifest["split_version"]
        records = changed_records
        manifest = changed_manifest
        split_by_group: dict[str, set[str]] = defaultdict(set)
        for record in manifest["images"]:
            split_by_group[record["group_id"]].add(record["split"])
        assert all(len(splits) == 1 for splits in split_by_group.values())
        try:
            make_split(records, "Japan", 0.25, 7, 3, 4)
        except ValueError as error:
            assert "validation has" in str(error) and "below the requested minimum" in str(error)
        else:
            raise AssertionError("split accepted an inadequate positive validation set")
        manifest["data_root"] = str(root)
        manifest_path = root / "split.json"
        write_json(manifest_path, manifest)
        output_root = root / "processed" / "rdd2022"
        convert_command(argparse.Namespace(manifest=str(manifest_path), root=str(root), out=str(output_root), overlays=1))
        test_labels = list((output_root / "labels" / "test").glob("*.txt"))
        assert test_labels
        label_rows = [line.split() for line in test_labels[0].read_text(encoding="utf-8").splitlines()]
        assert sorted(int(row[0]) for row in label_rows) == [2, 3]
        overlays = list((output_root.parent / "overlays").glob("*.jpg"))
        assert overlays
        test_record = next(record for record in manifest["images"] if record["split"] == "test")
        overlay_path = output_root.parent / "overlays" / f"{test_record['image_id']}.jpg"
        with Image.open(overlay_path) as overlay:
            assert overlay.size == (test_record["width"], test_record["height"])
            red, green, blue = overlay.convert("RGB").getpixel((10, 10))
        assert green > 150 and red < 150 and blue < 150, (red, green, blue)
    print("RoadInspect data self-check passed (VOC coordinates, invalid boxes, inventory, frozen country split, group isolation).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inventory = sub.add_parser("inventory", help="count images and labels by country before selecting a holdout")
    inventory.add_argument("--root", default="data/raw/RDD2022", help="extracted RDD2022 directory")
    inventory.add_argument("--out", default="data/processed/rdd2022_inventory.json")
    inventory.set_defaults(func=inventory_command)
    freeze = sub.add_parser("freeze-split", help="create a non-overwritable train/validation/country-holdout manifest")
    freeze.add_argument("--root", default="data/raw/RDD2022")
    freeze.add_argument("--holdout-country", required=True, help="country chosen after inspecting inventory counts")
    freeze.add_argument("--min-holdout-potholes", type=int, required=True, help="minimum annotated pothole instances required to freeze this holdout")
    freeze.add_argument("--min-validation-pothole-images", type=int, default=20, help="minimum pothole-positive validation images after group-aware assignment")
    freeze.add_argument("--val-fraction", type=float, default=0.2)
    freeze.add_argument("--seed", type=int, default=2026)
    freeze.add_argument("--out", default="data/processed/rdd2022_split_v1.json")
    freeze.set_defaults(func=freeze_command)
    convert = sub.add_parser("convert", help="convert frozen XML annotations to YOLO and render overlays")
    convert.add_argument("--manifest", default="data/processed/rdd2022_split_v1.json")
    convert.add_argument("--root", default="data/raw/RDD2022")
    convert.add_argument("--out", default="data/processed/rdd2022")
    convert.add_argument("--overlays", type=int, default=20, help="render at most this many overlays per split; use 0 to skip")
    convert.set_defaults(func=convert_command)
    check = sub.add_parser("self-check", help="run small synthetic checks without the RDD2022 archive")
    check.set_defaults(func=lambda _args: (self_check(), 0)[1])
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return int(args.func(args))
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
