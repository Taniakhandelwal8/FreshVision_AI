"""Dataset validation and analysis script for FreshVision AI.

Inspects the 20-class produce freshness dataset (10 produce types x Fresh/Rotten),
validates directory layout, naming conventions, image integrity, duplicates,
and class balance, and writes structured reports to ``reports/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".gif",
    ".tiff",
    ".tif",
}
SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "test": "test",
    "testing": "test",
}
IGNORED_FILENAMES = {".gitkeep", ".ds_store", "thumbs.db", "desktop.ini"}
DEFAULT_EXPECTED_CLASSES = 20
DEFAULT_EXPECTED_PRODUCE = 10


@dataclass
class DatasetLayout:
    """Resolved dataset root and whether it uses train/validation/test splits."""

    root: Path
    has_splits: bool
    split_dirs: dict[str, Path]
    zip_archives: list[Path] = field(default_factory=list)


@dataclass
class ImageIssue:
    """Details about a corrupted or unsupported file."""

    path: str
    class_name: str
    split: str
    reason: str


def get_project_root() -> Path:
    """Return the FreshVision AI repository root directory."""
    return Path(__file__).resolve().parent.parent


def find_zip_archives(project_root: Path) -> list[Path]:
    """Locate any ZIP archives inside common dataset directories."""
    archives: list[Path] = []
    for candidate in (project_root, project_root / "data", project_root / "data" / "raw", project_root / "dataset"):
        if candidate.is_dir():
            archives.extend(sorted(candidate.glob("*.zip")))
    seen: set[Path] = set()
    unique: list[Path] = []
    for archive in archives:
        resolved = archive.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(archive)
    return unique


def _meaningful_children(directory: Path) -> list[Path]:
    """List directory entries excluding hidden/placeholder metadata files."""
    if not directory.is_dir():
        return []
    return [
        entry
        for entry in sorted(directory.iterdir())
        if entry.name.lower() not in IGNORED_FILENAMES and not entry.name.startswith(".")
    ]


def _resolve_layout_from_root(root: Path) -> DatasetLayout | None:
    """Inspect a candidate root directory and return a DatasetLayout if populated."""
    children = _meaningful_children(root)
    subdirs = [child for child in children if child.is_dir()]
    if not subdirs:
        return None

    split_dirs: dict[str, Path] = {}
    for subdir in subdirs:
        canonical = SPLIT_ALIASES.get(subdir.name.lower())
        if canonical:
            split_dirs[canonical] = subdir

    if split_dirs:
        # Ensure at least one split folder contains class directories.
        has_class_dirs = any(
            any(item.is_dir() for item in _meaningful_children(sdir))
            for sdir in split_dirs.values()
        )
        if has_class_dirs:
            return DatasetLayout(root=root, has_splits=True, split_dirs=split_dirs)

    # Unwrap a single nested container folder (e.g. data/raw/fruits_dataset/...).
    if len(subdirs) == 1 and not any(child.is_file() for child in children):
        nested = _resolve_layout_from_root(subdirs[0])
        if nested is not None:
            return nested

    # Flat class layout: root/<ClassName>/...
    return DatasetLayout(root=root, has_splits=False, split_dirs={"all": root})


def discover_dataset(project_root: Path, explicit_dir: Path | None = None) -> tuple[DatasetLayout | None, list[Path], list[Path]]:
    """Search for the dataset in explicit or standard project locations."""
    zip_archives = find_zip_archives(project_root)

    if explicit_dir is not None:
        searched = [explicit_dir]
        layout = _resolve_layout_from_root(explicit_dir)
        if layout is not None:
            layout.zip_archives = zip_archives
        return layout, searched, zip_archives

    candidates = [
        project_root / "dataset",
        project_root / "data" / "processed",
        project_root / "data" / "raw",
    ]
    for candidate in candidates:
        layout = _resolve_layout_from_root(candidate)
        if layout is not None:
            layout.zip_archives = zip_archives
            return layout, candidates, zip_archives

    return None, candidates, zip_archives


def parse_class_label(class_name: str) -> tuple[str, str | None, str]:
    """Parse produce name, freshness condition ('Fresh'/'Rotten'), and naming style.

    Supports formats such as:
    - ``Apple___Fresh`` / ``Apple___Rotten`` (Keras triple-underscore convention)
    - ``Apple_Fresh`` / ``Apple-Fresh`` / ``Fresh_Apple`` / ``Rotten_Apple``
    - ``freshapples`` / ``rottenapples``
    """
    triple_match = re.match(r"^(?P<produce>.+?)___(?P<cond>Fresh|Rotten)$", class_name, re.IGNORECASE)
    if triple_match:
        produce = _normalize_produce_name(triple_match.group("produce"))
        cond = triple_match.group("cond").capitalize()
        style = "triple_underscore_suffix" if triple_match.group("cond") in ("Fresh", "Rotten") else "triple_underscore_case_mismatch"
        return produce, cond, style

    suffix_match = re.match(r"^(?P<produce>.+?)[_\-\s]+(?P<cond>fresh|rotten)$", class_name, re.IGNORECASE)
    if suffix_match:
        produce = _normalize_produce_name(suffix_match.group("produce"))
        cond = suffix_match.group("cond").capitalize()
        return produce, cond, "separator_suffix"

    prefix_match = re.match(r"^(?P<cond>fresh|rotten)[_\-\s]+(?P<produce>.+)$", class_name, re.IGNORECASE)
    if prefix_match:
        produce = _normalize_produce_name(prefix_match.group("produce"))
        cond = prefix_match.group("cond").capitalize()
        return produce, cond, "separator_prefix"

    compact_match = re.match(r"^(?P<cond>fresh|rotten)(?P<produce>[a-zA-Z0-9]+)$", class_name, re.IGNORECASE)
    if compact_match:
        produce = _normalize_produce_name(compact_match.group("produce"))
        cond = compact_match.group("cond").capitalize()
        return produce, cond, "compact_prefix"

    return _normalize_produce_name(class_name), None, "unrecognized"


def _normalize_produce_name(raw_name: str) -> str:
    """Normalize a produce identifier for grouping Fresh and Rotten pairs."""
    cleaned = re.sub(r"[_\-]+", " ", raw_name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.title() if cleaned else raw_name


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_image_file(file_path: Path) -> tuple[bool, str | None]:
    """Verify an image file can be opened and decoded without modifying it."""
    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            img.load()
        return True, None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def analyze_dataset(
    layout: DatasetLayout,
    project_root: Path,
    expected_classes: int = DEFAULT_EXPECTED_CLASSES,
) -> dict[str, Any]:
    """Walk the dataset directory, validate images, and compute statistics."""
    class_names_set: set[str] = set()
    split_class_dirs: dict[str, dict[str, Path]] = defaultdict(dict)

    for split_name, split_path in layout.split_dirs.items():
        for entry in _meaningful_children(split_path):
            if entry.is_dir():
                class_names_set.add(entry.name)
                split_class_dirs[split_name][entry.name] = entry

    all_classes = sorted(class_names_set)
    class_records: dict[str, dict[str, Any]] = {}
    corrupted_images: list[ImageIssue] = []
    unsupported_files: list[ImageIssue] = []
    hash_index: dict[str, list[dict[str, str]]] = defaultdict(list)

    total_files_scanned = 0
    total_valid_images = 0
    progress_interval = 500

    for class_name in all_classes:
        produce, condition, naming_style = parse_class_label(class_name)
        split_counts: dict[str, int] = {}
        valid_count = 0
        corrupted_count = 0
        unsupported_count = 0

        for split_name in layout.split_dirs:
            class_dir = split_class_dirs[split_name].get(class_name)
            if class_dir is None:
                split_counts[split_name] = 0
                continue

            split_valid = 0
            for file_path in sorted(class_dir.rglob("*")):
                if not file_path.is_file():
                    continue
                if file_path.name.lower() in IGNORED_FILENAMES or file_path.name.startswith("."):
                    continue

                total_files_scanned += 1
                if total_files_scanned % progress_interval == 0:
                    print(
                        f"Validation progress: {total_files_scanned:,} files scanned...",
                        flush=True,
                    )
                rel_path = _safe_relative(file_path, project_root)
                ext = file_path.suffix.lower()

                if ext not in SUPPORTED_EXTENSIONS:
                    unsupported_count += 1
                    unsupported_files.append(
                        ImageIssue(
                            path=rel_path,
                            class_name=class_name,
                            split=split_name,
                            reason=f"Unsupported extension '{ext or '<none>'}'",
                        )
                    )
                    continue

                is_valid, err_reason = validate_image_file(file_path)
                if not is_valid:
                    corrupted_count += 1
                    corrupted_images.append(
                        ImageIssue(
                            path=rel_path,
                            class_name=class_name,
                            split=split_name,
                            reason=err_reason or "Unreadable image",
                        )
                    )
                    continue

                split_valid += 1
                valid_count += 1
                total_valid_images += 1
                file_hash = compute_sha256(file_path)
                hash_index[file_hash].append(
                    {
                        "path": rel_path,
                        "class_name": class_name,
                        "split": split_name,
                    }
                )

            split_counts[split_name] = split_valid

        class_records[class_name] = {
            "class_name": class_name,
            "produce": produce,
            "condition": condition or "Unknown",
            "naming_style": naming_style,
            "valid_images": valid_count,
            "corrupted_images": corrupted_count,
            "unsupported_files": unsupported_count,
            "split_counts": split_counts,
        }

    return _build_summary(
        layout=layout,
        project_root=project_root,
        expected_classes=expected_classes,
        all_classes=all_classes,
        split_class_dirs=split_class_dirs,
        class_records=class_records,
        corrupted_images=corrupted_images,
        unsupported_files=unsupported_files,
        hash_index=hash_index,
        total_files_scanned=total_files_scanned,
        total_valid_images=total_valid_images,
    )


def _safe_relative(path: Path, root: Path) -> str:
    """Return a POSIX-style relative path when under root, else absolute POSIX."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _build_summary(
    *,
    layout: DatasetLayout,
    project_root: Path,
    expected_classes: int,
    all_classes: list[str],
    split_class_dirs: dict[str, dict[str, Path]],
    class_records: dict[str, dict[str, Any]],
    corrupted_images: list[ImageIssue],
    unsupported_files: list[ImageIssue],
    hash_index: dict[str, list[dict[str, str]]],
    total_files_scanned: int,
    total_valid_images: int,
) -> dict[str, Any]:
    """Aggregate produce totals, missing classes, duplicates, and imbalance metrics."""
    produce_map: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"fresh_class": None, "rotten_class": None, "fresh_count": 0, "rotten_count": 0, "unknown_count": 0}
    )
    total_fresh = 0
    total_rotten = 0
    naming_issues: list[str] = []
    naming_styles: set[str] = set()

    for cname, rec in class_records.items():
        produce = rec["produce"]
        cond = rec["condition"]
        style = rec["naming_style"]
        naming_styles.add(style)

        if cond == "Fresh":
            total_fresh += rec["valid_images"]
            produce_map[produce]["fresh_class"] = cname
            produce_map[produce]["fresh_count"] += rec["valid_images"]
        elif cond == "Rotten":
            total_rotten += rec["valid_images"]
            produce_map[produce]["rotten_class"] = cname
            produce_map[produce]["rotten_count"] += rec["valid_images"]
        else:
            produce_map[produce]["unknown_count"] += rec["valid_images"]
            naming_issues.append(f"Class '{cname}' does not clearly specify Fresh or Rotten.")

        if style != "triple_underscore_suffix":
            naming_issues.append(
                f"Class '{cname}' uses '{style}' instead of recommended '<Produce>___<Fresh|Rotten>' format."
            )

    missing_classes: list[str] = []
    for produce, info in sorted(produce_map.items()):
        if info["fresh_class"] is None:
            missing_classes.append(f"{produce}___Fresh (missing Fresh pair for '{produce}')")
        if info["rotten_class"] is None:
            missing_classes.append(f"{produce}___Rotten (missing Rotten pair for '{produce}')")

    # Missing classes across splits (when train/validation/test folders exist).
    split_missing: dict[str, list[str]] = {}
    if layout.has_splits:
        for split_name in layout.split_dirs:
            missing_in_split = [c for c in all_classes if c not in split_class_dirs[split_name]]
            if missing_in_split:
                split_missing[split_name] = missing_in_split

    # Duplicate groups and cross-split data leakage detection.
    duplicate_groups: list[dict[str, Any]] = []
    total_extra_duplicates = 0
    cross_split_leakage_groups = 0
    cross_class_duplicate_groups = 0

    for file_hash, occurrences in hash_index.items():
        if len(occurrences) > 1:
            total_extra_duplicates += len(occurrences) - 1
            splits = {item["split"] for item in occurrences}
            classes = {item["class_name"] for item in occurrences}
            is_cross_split = len(splits) > 1
            is_cross_class = len(classes) > 1
            if is_cross_split:
                cross_split_leakage_groups += 1
            if is_cross_class:
                cross_class_duplicate_groups += 1
            duplicate_groups.append(
                {
                    "sha256": file_hash,
                    "count": len(occurrences),
                    "cross_split_leakage": is_cross_split,
                    "cross_class_conflict": is_cross_class,
                    "files": occurrences,
                }
            )

    counts = [rec["valid_images"] for rec in class_records.values()]
    imbalance = _compute_imbalance_metrics(class_records, counts)

    class_count_diff = expected_classes - len(all_classes)
    issues_blocking: list[str] = []
    if len(all_classes) != expected_classes:
        issues_blocking.append(
            f"Expected {expected_classes} classes, found {len(all_classes)} "
            f"(difference: {class_count_diff:+d})."
        )
    if missing_classes:
        issues_blocking.append(f"{len(missing_classes)} missing Fresh/Rotten pair class(es) detected.")
    if total_valid_images == 0:
        issues_blocking.append("No valid images found in dataset.")
    if split_missing:
        issues_blocking.append("Some splits are missing classes present in other splits.")

    validation_passed = len(issues_blocking) == 0 and len(corrupted_images) == 0

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": _safe_relative(layout.root, project_root),
        "has_splits": layout.has_splits,
        "splits": list(layout.split_dirs.keys()),
        "expected_class_count": expected_classes,
        "detected_class_count": len(all_classes),
        "detected_produce_count": len(produce_map),
        "classes": all_classes,
        "validation_passed": validation_passed,
        "blocking_issues": issues_blocking,
        "totals": {
            "files_scanned": total_files_scanned,
            "valid_images": total_valid_images,
            "fresh_images": total_fresh,
            "rotten_images": total_rotten,
            "corrupted_images": len(corrupted_images),
            "unsupported_files": len(unsupported_files),
            "duplicate_groups": len(duplicate_groups),
            "duplicate_extra_files": total_extra_duplicates,
            "cross_split_leakage_groups": cross_split_leakage_groups,
            "cross_class_duplicate_groups": cross_class_duplicate_groups,
        },
        "missing_classes": missing_classes,
        "split_missing_classes": split_missing,
        "naming_styles_detected": sorted(naming_styles),
        "naming_warnings": naming_issues,
        "imbalance": imbalance,
        "per_class": [class_records[c] for c in all_classes],
        "per_produce": [
            {
                "produce": produce,
                "fresh_class": info["fresh_class"],
                "rotten_class": info["rotten_class"],
                "fresh_images": info["fresh_count"],
                "rotten_images": info["rotten_count"],
                "total_images": info["fresh_count"] + info["rotten_count"] + info["unknown_count"],
            }
            for produce, info in sorted(produce_map.items())
        ],
        "corrupted_image_details": [issue.__dict__ for issue in corrupted_images],
        "unsupported_file_details": [issue.__dict__ for issue in unsupported_files],
        "duplicate_image_details": duplicate_groups,
    }


def _compute_imbalance_metrics(
    class_records: dict[str, dict[str, Any]],
    counts: list[int],
) -> dict[str, Any]:
    """Calculate class distribution statistics and flag underrepresented/overrepresented classes."""
    if not counts:
        return {
            "min_count": 0,
            "max_count": 0,
            "mean_count": 0.0,
            "median_count": 0.0,
            "std_dev": 0.0,
            "imbalance_ratio": None,
            "severity": "NO_DATA",
            "underrepresented_classes": [],
            "overrepresented_classes": [],
        }

    min_count = min(counts)
    max_count = max(counts)
    mean_count = statistics.mean(counts)
    median_count = statistics.median(counts)
    std_dev = statistics.pstdev(counts) if len(counts) > 1 else 0.0
    ratio = (max_count / min_count) if min_count > 0 else math.inf

    if min_count == 0:
        severity = "SEVERE (empty class present)"
    elif ratio >= 3.0:
        severity = "HIGH"
    elif ratio >= 1.5:
        severity = "MODERATE"
    else:
        severity = "BALANCED"

    underrepresented = [
        {"class_name": cname, "count": rec["valid_images"]}
        for cname, rec in sorted(class_records.items())
        if mean_count > 0 and rec["valid_images"] < 0.7 * mean_count
    ]
    overrepresented = [
        {"class_name": cname, "count": rec["valid_images"]}
        for cname, rec in sorted(class_records.items())
        if mean_count > 0 and rec["valid_images"] > 1.3 * mean_count
    ]

    return {
        "min_count": min_count,
        "max_count": max_count,
        "mean_count": round(mean_count, 2),
        "median_count": round(float(median_count), 2),
        "std_dev": round(std_dev, 2),
        "imbalance_ratio": round(ratio, 2) if math.isfinite(ratio) else None,
        "severity": severity,
        "underrepresented_classes": underrepresented,
        "overrepresented_classes": overrepresented,
    }


def write_csv_report(summary: dict[str, Any], output_path: Path) -> None:
    """Write per-class distribution metrics to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    splits = summary["splits"]
    total_valid = max(summary["totals"]["valid_images"], 1)

    fieldnames = [
        "class_name",
        "produce",
        "condition",
        "valid_images",
        "percentage_of_total",
        "corrupted_images",
        "unsupported_files",
        "naming_style",
    ] + [f"split_{s}" for s in splits]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in summary["per_class"]:
            row: dict[str, Any] = {
                "class_name": rec["class_name"],
                "produce": rec["produce"],
                "condition": rec["condition"],
                "valid_images": rec["valid_images"],
                "percentage_of_total": round((rec["valid_images"] / total_valid) * 100.0, 2),
                "corrupted_images": rec["corrupted_images"],
                "unsupported_files": rec["unsupported_files"],
                "naming_style": rec["naming_style"],
            }
            for s in splits:
                row[f"split_{s}"] = rec["split_counts"].get(s, 0)
            writer.writerow(row)


def write_json_report(summary: dict[str, Any], output_path: Path) -> None:
    """Write the complete structured validation summary to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


def write_text_report(summary: dict[str, Any], output_path: Path) -> None:
    """Write a human-readable validation report to TXT."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = format_text_summary(summary)
    output_path.write_text(text, encoding="utf-8")


def format_text_summary(summary: dict[str, Any]) -> str:
    """Format the validation summary as readable plain text."""
    totals = summary["totals"]
    imbalance = summary["imbalance"]
    lines = [
        "=" * 76,
        "FreshVision AI - Dataset Validation Report",
        "=" * 76,
        f"Generated (UTC)         : {summary['generated_at_utc']}",
        f"Dataset Root            : {summary['dataset_root']}",
        f"Split Structure         : {'Yes (' + ', '.join(summary['splits']) + ')' if summary['has_splits'] else 'Flat (no train/validation/test splits)'}",
        f"Validation Status       : {'PASSED' if summary['validation_passed'] else 'ISSUES DETECTED'}",
        f"Detected Classes        : {summary['detected_class_count']} / {summary['expected_class_count']} expected",
        f"Detected Produce Types  : {summary['detected_produce_count']}",
        "",
        "--- Image Totals ---",
        f"Total Files Scanned     : {totals['files_scanned']}",
        f"Total Valid Images      : {totals['valid_images']}",
        f"  Fresh Images          : {totals['fresh_images']}",
        f"  Rotten Images         : {totals['rotten_images']}",
        f"Corrupted Images        : {totals['corrupted_images']}",
        f"Unsupported Files       : {totals['unsupported_files']}",
        f"Duplicate Hash Groups   : {totals['duplicate_groups']} ({totals['duplicate_extra_files']} extra duplicate files)",
        f"  Cross-Split Leakage   : {totals['cross_split_leakage_groups']} group(s)",
        f"  Cross-Class Conflicts : {totals['cross_class_duplicate_groups']} group(s)",
        "",
        "--- Class Distribution (20 Classes) ---",
    ]

    for rec in summary["per_class"]:
        split_detail = ""
        if summary["has_splits"]:
            parts = [f"{s}={rec['split_counts'].get(s, 0)}" for s in summary["splits"]]
            split_detail = f" [{', '.join(parts)}]"
        lines.append(
            f"  {rec['class_name']:<32} {rec['valid_images']:>6} valid"
            f" | {rec['corrupted_images']} corrupted | {rec['unsupported_files']} unsupported{split_detail}"
        )

    lines.extend(["", "--- Distribution by Produce Type ---"])
    for prod in summary["per_produce"]:
        lines.append(
            f"  {prod['produce']:<22} Fresh={prod['fresh_images']:>5} | "
            f"Rotten={prod['rotten_images']:>5} | Total={prod['total_images']:>6}"
        )

    lines.extend(
        [
            "",
            "--- Class Imbalance Analysis ---",
            f"  Min / Max / Mean / Median : {imbalance['min_count']} / {imbalance['max_count']} / "
            f"{imbalance['mean_count']} / {imbalance['median_count']}",
            f"  Std Dev                   : {imbalance['std_dev']}",
            f"  Imbalance Ratio (Max/Min) : {imbalance['imbalance_ratio']}",
            f"  Severity                  : {imbalance['severity']}",
        ]
    )

    lines.extend(["", "--- Missing Classes Report ---"])
    if summary["missing_classes"]:
        for item in summary["missing_classes"]:
            lines.append(f"  - {item}")
    else:
        lines.append("  None (all detected produce types have both Fresh and Rotten pairs).")

    if summary["split_missing_classes"]:
        lines.append("  Missing classes within splits:")
        for split_name, missing in summary["split_missing_classes"].items():
            lines.append(f"    {split_name}: {', '.join(missing)}")

    lines.extend(["", "--- Naming Convention Check ---"])
    if summary["naming_warnings"]:
        for warn in summary["naming_warnings"]:
            lines.append(f"  - {warn}")
    else:
        lines.append("  All classes follow <Produce>___<Fresh|Rotten> convention.")

    lines.extend(["", "--- Corrupted Images Report (Manual Review) ---"])
    if summary["corrupted_image_details"]:
        for item in summary["corrupted_image_details"]:
            lines.append(f"  - {item['path']} ({item['reason']})")
    else:
        lines.append("  None detected.")

    lines.extend(["", "--- Unsupported Files Report ---"])
    if summary["unsupported_file_details"]:
        for item in summary["unsupported_file_details"]:
            lines.append(f"  - {item['path']} ({item['reason']})")
    else:
        lines.append("  None detected.")

    lines.extend(["", "--- Duplicate Images Report (SHA-256, Manual Review) ---"])
    if summary["duplicate_image_details"]:
        for group in summary["duplicate_image_details"]:
            flags = []
            if group["cross_split_leakage"]:
                flags.append("CROSS-SPLIT LEAKAGE")
            if group["cross_class_conflict"]:
                flags.append("CROSS-CLASS CONFLICT")
            flag_str = f" [{' | '.join(flags)}]" if flags else ""
            lines.append(f"  Hash {group['sha256'][:12]}... ({group['count']} copies){flag_str}:")
            for f in group["files"]:
                lines.append(f"    - {f['path']} (split={f['split']}, class={f['class_name']})")
    else:
        lines.append("  None detected.")

    if summary["blocking_issues"]:
        lines.extend(["", "--- Blocking Issues ---"])
        for issue in summary["blocking_issues"]:
            lines.append(f"  ! {issue}")

    lines.append("=" * 76)
    return "\n".join(lines) + "\n"


def generate_distribution_chart(summary: dict[str, Any], output_path: Path) -> str:
    """Render a bar chart of image counts across all classes.

    Uses matplotlib when installed, falling back to Pillow so the script
    remains runnable in minimal Python environments.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    per_class = summary["per_class"]
    if not per_class:
        raise ValueError("Cannot generate chart: no class counts available.")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [rec["class_name"] for rec in per_class]
        counts = [rec["valid_images"] for rec in per_class]
        colors = [
            "#2e7d32" if rec["condition"] == "Fresh" else ("#c62828" if rec["condition"] == "Rotten" else "#546e7a")
            for rec in per_class
        ]

        fig, ax = plt.subplots(figsize=(14, 7))
        bars = ax.bar(range(len(labels)), counts, color=colors, edgecolor="#263238", linewidth=0.6)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
        ax.set_ylabel("Number of Valid Images")
        ax.set_title(
            f"FreshVision AI - Class Distribution ({summary['detected_class_count']} Classes, "
            f"{summary['totals']['valid_images']} Total Images)"
        )
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                str(count),
                ha="center",
                va="bottom",
                fontsize=8,
            )

        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return "matplotlib"
    except ImportError:
        _render_chart_with_pillow(summary, output_path)
        return "pillow"


def _render_chart_with_pillow(summary: dict[str, Any], output_path: Path) -> None:
    """Fallback horizontal bar chart renderer using Pillow."""
    from PIL import ImageDraw, ImageFont

    per_class = summary["per_class"]
    font = ImageFont.load_default()
    row_h = 28
    top_pad = 60
    bottom_pad = 40
    left_pad = 240
    right_pad = 90
    bar_area_w = 600
    width = left_pad + bar_area_w + right_pad
    height = top_pad + len(per_class) * row_h + bottom_pad

    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    title = (
        f"FreshVision AI - Class Distribution ({summary['detected_class_count']} Classes, "
        f"{summary['totals']['valid_images']} Images)"
    )
    draw.text((20, 18), title, fill=(20, 20, 20), font=font)

    max_count = max((rec["valid_images"] for rec in per_class), default=1) or 1
    for idx, rec in enumerate(per_class):
        y0 = top_pad + idx * row_h
        y1 = y0 + row_h - 8
        count = rec["valid_images"]
        bar_w = int((count / max_count) * bar_area_w)
        color = (46, 125, 50) if rec["condition"] == "Fresh" else (
            (198, 40, 40) if rec["condition"] == "Rotten" else (84, 110, 122)
        )
        draw.text((15, y0 + 4), rec["class_name"][:32], fill=(30, 30, 30), font=font)
        draw.rectangle([left_pad, y0 + 2, left_pad + max(bar_w, 1), y1], fill=color)
        draw.text((left_pad + bar_w + 8, y0 + 4), str(count), fill=(30, 30, 30), font=font)

    img.save(output_path, format="PNG")


def format_missing_dataset_message(searched_paths: list[Path], zip_archives: list[Path], project_root: Path) -> str:
    """Return a clear diagnostic message when no dataset is present in the project."""
    lines = [
        "=" * 76,
        "FreshVision AI - Dataset Validation FAILED (Dataset Missing)",
        "=" * 76,
        "No food freshness dataset was found in the workspace.",
        "",
        "Searched locations:",
    ]
    for path in searched_paths:
        lines.append(f"  - {_safe_relative(path, project_root)} (empty or missing class folders)")

    if zip_archives:
        lines.append("")
        lines.append("ZIP archives detected (extract before validation):")
        for archive in zip_archives:
            lines.append(f"  - {_safe_relative(archive, project_root)}")

    lines.extend(
        [
            "",
            "Required dataset structure (20 classes: 10 produce types x Fresh & Rotten):",
            "  dataset/",
            "    train/",
            "      <Produce>___Fresh/",
            "      <Produce>___Rotten/",
            "      ... (20 class folders total)",
            "    validation/",
            "      ...",
            "    test/",
            "      ...",
            "",
            "Next steps:",
            "  1. Place the 20-class produce dataset under 'dataset/' (or 'data/raw/').",
            "  2. If your dataset is in a ZIP archive, extract it first.",
            "  3. Re-run: python scripts/validate_dataset.py",
            "=" * 76,
        ]
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Validate FreshVision AI 20-class food freshness dataset.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional path to the dataset root directory.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Optional directory for generated reports (defaults to <project_root>/reports).",
    )
    parser.add_argument(
        "--expected-classes",
        type=int,
        default=DEFAULT_EXPECTED_CLASSES,
        help="Expected total number of classes (default: 20).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for dataset validation CLI."""
    args = parse_args(argv)
    project_root = get_project_root()
    reports_dir = args.reports_dir if args.reports_dir is not None else project_root / "reports"

    layout, searched, zip_archives = discover_dataset(project_root, explicit_dir=args.dataset_dir)
    if layout is None:
        print(format_missing_dataset_message(searched, zip_archives, project_root), file=sys.stderr)
        return 1

    summary = analyze_dataset(layout, project_root=project_root, expected_classes=args.expected_classes)

    txt_path = reports_dir / "dataset_validation_report.txt"
    csv_path = reports_dir / "dataset_class_distribution.csv"
    json_path = reports_dir / "dataset_summary.json"
    png_path = reports_dir / "dataset_class_distribution.png"

    write_text_report(summary, txt_path)
    write_csv_report(summary, csv_path)
    write_json_report(summary, json_path)

    chart_backend = None
    if summary["per_class"]:
        chart_backend = generate_distribution_chart(summary, png_path)

    print(format_text_summary(summary))
    print("Generated reports:")
    print(f"  - {_safe_relative(txt_path, project_root)}")
    print(f"  - {_safe_relative(csv_path, project_root)}")
    print(f"  - {_safe_relative(json_path, project_root)}")
    if chart_backend is not None:
        print(f"  - {_safe_relative(png_path, project_root)} (rendered with {chart_backend})")

    return 0 if summary["validation_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
