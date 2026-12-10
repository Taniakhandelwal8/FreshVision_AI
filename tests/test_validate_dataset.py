"""Unit tests for scripts/validate_dataset.py using temporary in-memory fixtures."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import validate_dataset as vd  # noqa: E402


PRODUCE_TYPES = [
    "Apple",
    "Banana",
    "Carrot",
    "Cucumber",
    "Mango",
    "Orange",
    "Potato",
    "Strawberry",
    "Tomato",
    "Watermelon",
]


def _create_sample_image(path: Path, color: tuple[int, int, int], fmt: str = "JPEG") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (16, 16), color=color)
    img.save(path, format=fmt)


class TestValidateDataset(unittest.TestCase):
    """Verify dataset discovery, validation checks, and report generation."""

    def test_missing_dataset_returns_nonzero_and_writes_no_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            reports_dir = tmp_root / "reports"
            rc = vd.main(["--dataset-dir", str(tmp_root / "nonexistent"), "--reports-dir", str(reports_dir)])
            self.assertEqual(rc, 1)
            self.assertFalse(reports_dir.exists())

    def test_valid_20_class_split_dataset_passes_and_generates_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            dataset_dir = tmp_root / "dataset"
            reports_dir = tmp_root / "reports"

            for idx, produce in enumerate(PRODUCE_TYPES):
                for cond_idx, cond in enumerate(("Fresh", "Rotten")):
                    cls_name = f"{produce}___{cond}"
                    for split_idx, split in enumerate(("train", "validation", "test")):
                        _create_sample_image(
                            dataset_dir / split / cls_name / f"{split}_1.jpg",
                            color=(
                                (idx * 20 + split_idx * 7) % 255,
                                (cond_idx * 100 + 50 + split_idx * 13) % 255,
                                (80 + split_idx * 40) % 255,
                            ),
                            fmt="JPEG",
                        )

            rc = vd.main(["--dataset-dir", str(dataset_dir), "--reports-dir", str(reports_dir)])
            self.assertEqual(rc, 0)

            txt_file = reports_dir / "dataset_validation_report.txt"
            csv_file = reports_dir / "dataset_class_distribution.csv"
            json_file = reports_dir / "dataset_summary.json"
            png_file = reports_dir / "dataset_class_distribution.png"

            self.assertTrue(txt_file.is_file())
            self.assertTrue(csv_file.is_file())
            self.assertTrue(json_file.is_file())
            self.assertTrue(png_file.is_file())
            self.assertGreater(png_file.stat().st_size, 0)

            summary = json.loads(json_file.read_text(encoding="utf-8"))
            self.assertTrue(summary["validation_passed"])
            self.assertEqual(summary["detected_class_count"], 20)
            self.assertEqual(summary["detected_produce_count"], 10)
            self.assertEqual(summary["totals"]["valid_images"], 60)
            self.assertEqual(summary["totals"]["fresh_images"], 30)
            self.assertEqual(summary["totals"]["rotten_images"], 30)
            self.assertEqual(summary["totals"]["corrupted_images"], 0)
            self.assertEqual(summary["totals"]["duplicate_groups"], 0)

            with csv_file.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 20)
            self.assertEqual(rows[0]["split_train"], "1")

    def test_detects_corrupted_unsupported_duplicates_and_missing_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            dataset_dir = tmp_root / "dataset"
            reports_dir = tmp_root / "reports"

            img_a = dataset_dir / "train" / "Apple___Fresh" / "a.png"
            img_b = dataset_dir / "test" / "Apple___Fresh" / "b_dup.png"
            _create_sample_image(img_a, color=(10, 200, 10), fmt="PNG")
            img_b.parent.mkdir(parents=True, exist_ok=True)
            img_b.write_bytes(img_a.read_bytes())

            # Corrupted image file (not deleted)
            corrupt = dataset_dir / "train" / "Apple___Rotten" / "bad.jpg"
            corrupt.parent.mkdir(parents=True, exist_ok=True)
            corrupt.write_bytes(b"not-a-valid-jpeg")

            # Unsupported file
            unsupported = dataset_dir / "train" / "Apple___Rotten" / "notes.txt"
            unsupported.write_text("metadata", encoding="utf-8")

            # Missing Banana___Rotten pair
            _create_sample_image(dataset_dir / "train" / "Banana___Fresh" / "banana.jpg", color=(240, 220, 40))

            rc = vd.main(["--dataset-dir", str(dataset_dir), "--reports-dir", str(reports_dir)])
            self.assertEqual(rc, 2)

            # Original corrupted and duplicate files must remain untouched
            self.assertTrue(corrupt.is_file())
            self.assertTrue(img_b.is_file())

            summary = json.loads((reports_dir / "dataset_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["validation_passed"])
            self.assertEqual(summary["totals"]["corrupted_images"], 1)
            self.assertEqual(summary["totals"]["unsupported_files"], 1)
            self.assertEqual(summary["totals"]["duplicate_groups"], 1)
            self.assertEqual(summary["totals"]["cross_split_leakage_groups"], 1)
            self.assertTrue(any("Banana___Rotten" in item for item in summary["missing_classes"]))


if __name__ == "__main__":
    unittest.main()
