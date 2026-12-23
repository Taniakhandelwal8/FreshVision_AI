"""Unit tests for Task 3.2: src/food_quality_inspector.py."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.food_quality_inspector import (  # noqa: E402
    DEFAULT_CLASS_NAMES_PATH,
    FoodQualityInspector,
    QualityStatus,
    classify_confidence,
    determine_quality_status,
    extract_classification,
    inspect_prediction,
    load_class_names,
    main,
    parse_class_label,
)


def _make_one_hot_ish(
    num_classes: int,
    target_idx: int,
    target_prob: float,
    secondary_idx: int | None = None,
    secondary_prob: float = 0.0,
) -> np.ndarray:
    """Create a valid probability vector summing to 1.0."""
    probs = np.zeros(num_classes, dtype=np.float64)
    probs[target_idx] = target_prob
    if secondary_idx is not None:
        probs[secondary_idx] = secondary_prob
    remaining = 1.0 - float(np.sum(probs))
    other_count = num_classes - (2 if secondary_idx is not None else 1)
    share = remaining / other_count
    for idx in range(num_classes):
        if idx != target_idx and idx != secondary_idx:
            probs[idx] = share
    return probs


class TestClassNamesAndParsing(unittest.TestCase):
    """Tests for Subtask 3.2.1: produce type and freshness extraction."""

    def test_loads_project_class_names_20_classes(self) -> None:
        class_names = load_class_names(DEFAULT_CLASS_NAMES_PATH)
        self.assertEqual(len(class_names), 20)
        self.assertIn("Fresh_Apple", class_names)
        self.assertIn("Rotten_Tomato", class_names)
        self.assertIn("Fresh_Bellpepper", class_names)

    def test_all_20_project_classes_parse_cleanly(self) -> None:
        class_names = load_class_names(DEFAULT_CLASS_NAMES_PATH)
        produce_types: set[str] = set()
        freshness_values: set[str] = set()
        for label in class_names:
            produce, freshness = parse_class_label(label)
            produce_types.add(produce)
            freshness_values.add(freshness)
        self.assertEqual(len(produce_types), 10)
        self.assertEqual(freshness_values, {"Fresh", "Rotten"})
        self.assertIn("Bell Pepper", produce_types)

    def test_parse_label_variants(self) -> None:
        self.assertEqual(parse_class_label("Fresh_Apple"), ("Apple", "Fresh"))
        self.assertEqual(parse_class_label("Rotten_Bellpepper"), ("Bell Pepper", "Rotten"))
        self.assertEqual(parse_class_label("fresh_bell_pepper"), ("Bell Pepper", "Fresh"))
        self.assertEqual(parse_class_label("Tomato___Rotten"), ("Tomato", "Rotten"))
        self.assertEqual(parse_class_label("Banana___Fresh"), ("Banana", "Fresh"))
        self.assertEqual(parse_class_label("Mango_Fresh"), ("Mango", "Fresh"))

    def test_parse_invalid_labels_raise_value_error(self) -> None:
        for bad in (
            "",
            "   ",
            "Apple",
            "Unknown_Apple",
            "Fresh_",
            "___Fresh",
            "A___B___C",
            "Fresh_Fresh",
            "Rotten_Rotten",
            "Fresh_Rotten",
        ):
            with self.subTest(label=bad):
                with self.assertRaises(ValueError):
                    parse_class_label(bad)

    def test_extract_classification_1d_and_2d_single_batch(self) -> None:
        class_names = load_class_names(DEFAULT_CLASS_NAMES_PATH)
        target_idx = class_names.index("Fresh_Strawberry")
        probs = _make_one_hot_ish(len(class_names), target_idx, 0.91)

        cls_1d, norm_1d = extract_classification(probs, class_names)
        self.assertEqual(cls_1d.class_index, target_idx)
        self.assertEqual(cls_1d.produce_type, "Strawberry")
        self.assertEqual(cls_1d.freshness, "Fresh")
        self.assertAlmostEqual(float(np.sum(norm_1d)), 1.0, places=6)

        cls_2d, _ = extract_classification(probs.reshape(1, -1), class_names)
        self.assertEqual(cls_2d, cls_1d)

    def test_extract_classification_from_logits(self) -> None:
        class_names = load_class_names(DEFAULT_CLASS_NAMES_PATH)
        target_idx = class_names.index("Rotten_Banana")
        logits = np.full(len(class_names), -2.0, dtype=np.float64)
        logits[target_idx] = 4.5

        cls_res, probs = extract_classification(logits, class_names, from_logits=True)
        self.assertEqual(cls_res.class_index, target_idx)
        self.assertEqual(cls_res.produce_type, "Banana")
        self.assertEqual(cls_res.freshness, "Rotten")
        self.assertGreater(float(probs[target_idx]), 0.95)
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=6)

    def test_invalid_prediction_vectors_rejected(self) -> None:
        class_names = load_class_names(DEFAULT_CLASS_NAMES_PATH)
        with self.assertRaises(ValueError):
            extract_classification([0.5, 0.5], class_names)  # Wrong length
        with self.assertRaises(ValueError):
            extract_classification(np.zeros(20), class_names)  # Sum != 1
        bad_neg = np.zeros(20)
        bad_neg[0] = 1.2
        bad_neg[1] = -0.2
        with self.assertRaises(ValueError):
            extract_classification(bad_neg, class_names)  # Out of [0, 1]
        bad_nan = np.full(20, np.nan)
        with self.assertRaises(ValueError):
            extract_classification(bad_nan, class_names)  # NaN
        with self.assertRaises(ValueError):
            extract_classification(np.zeros((2, 20)), class_names)  # Multi-row batch
        bool_vec = [idx == 0 for idx in range(20)]
        with self.assertRaises(ValueError):
            extract_classification(bool_vec, class_names)  # Boolean vector rejected


class TestConfidenceAndQualityStatus(unittest.TestCase):
    """Tests for Subtask 3.2.2: confidence score and quality status."""

    def test_confidence_levels_and_boundaries(self) -> None:
        self.assertEqual(classify_confidence(0.95), "High")
        self.assertEqual(classify_confidence(0.80), "High")
        self.assertEqual(classify_confidence(0.7999), "Medium")
        self.assertEqual(classify_confidence(0.60), "Medium")
        self.assertEqual(classify_confidence(0.5999), "Low")
        self.assertEqual(classify_confidence(0.05), "Low")

    def test_quality_status_decision_matrix(self) -> None:
        status, label, _ = determine_quality_status("Fresh", 0.92)
        self.assertEqual(status, QualityStatus.PASS.value)
        self.assertIn("Fresh", label)

        status, label, _ = determine_quality_status("Fresh", 0.70)
        self.assertEqual(status, QualityStatus.REVIEW.value)
        self.assertIn("Fresh", label)

        status, label, _ = determine_quality_status("Rotten", 0.88)
        self.assertEqual(status, QualityStatus.REJECT.value)
        self.assertIn("Rotten", label)

        status, label, _ = determine_quality_status("Rotten", 0.65)
        self.assertEqual(status, QualityStatus.REVIEW.value)
        self.assertIn("Rotten", label)

        status, label, _ = determine_quality_status("Fresh", 0.42)
        self.assertEqual(status, QualityStatus.UNCERTAIN.value)
        self.assertIn("Uncertain", label)

        status, _, _ = determine_quality_status("Rotten", 0.35)
        self.assertEqual(status, QualityStatus.UNCERTAIN.value)

    def test_invalid_confidence_or_thresholds_raise(self) -> None:
        with self.assertRaises(ValueError):
            classify_confidence(-0.1)
        with self.assertRaises(ValueError):
            classify_confidence(1.1)
        with self.assertRaises(ValueError):
            classify_confidence(float("nan"))
        with self.assertRaises(ValueError):
            FoodQualityInspector(high_confidence_threshold=0.6, medium_confidence_threshold=0.8)
        with self.assertRaises(ValueError):
            determine_quality_status("Stale", 0.9)


class TestFoodQualityInspectorIntegration(unittest.TestCase):
    """End-to-end tests for FoodQualityInspector, formatting, and CLI."""

    def setUp(self) -> None:
        self.inspector = FoodQualityInspector()
        self.class_names = self.inspector.class_names

    def test_all_20_classes_across_confidence_bands(self) -> None:
        """Verify produce type, freshness, confidence, and status for all 20 classes."""
        expected_produce_map = {
            "Apple": "Apple",
            "Banana": "Banana",
            "Bellpepper": "Bell Pepper",
            "Carrot": "Carrot",
            "Cucumber": "Cucumber",
            "Mango": "Mango",
            "Orange": "Orange",
            "Potato": "Potato",
            "Strawberry": "Strawberry",
            "Tomato": "Tomato",
        }
        cases = [
            (0.92, "High", "PASS", "REJECT"),
            (0.80, "High", "PASS", "REJECT"),
            (0.72, "Medium", "REVIEW", "REVIEW"),
            (0.60, "Medium", "REVIEW", "REVIEW"),
            (0.45, "Low", "UNCERTAIN", "UNCERTAIN"),
        ]
        for idx, class_label in enumerate(self.class_names):
            expected_freshness, raw_produce = class_label.split("_", 1)
            expected_produce = expected_produce_map[raw_produce]
            for prob, exp_level, fresh_status, rotten_status in cases:
                with self.subTest(class_label=class_label, prob=prob):
                    vec = _make_one_hot_ish(len(self.class_names), idx, prob)
                    res = self.inspector.inspect_prediction(vec, source=f"{class_label}.jpg")
                    self.assertEqual(res.class_index, idx)
                    self.assertEqual(res.class_label, class_label)
                    self.assertEqual(res.produce_type, expected_produce)
                    self.assertEqual(res.freshness, expected_freshness)
                    self.assertAlmostEqual(res.confidence, prob, places=6)
                    self.assertAlmostEqual(res.confidence_percent, round(prob * 100.0, 2), places=2)
                    self.assertEqual(res.confidence_level, exp_level)
                    expected_status = fresh_status if expected_freshness == "Fresh" else rotten_status
                    self.assertEqual(res.quality_status, expected_status)
                    self.assertIsNotNone(res.produce_freshness_scores)

    def test_exact_threshold_preserved_against_float_rounding(self) -> None:
        """Exact 0.80 and 0.60 top-1 values must stay High/Medium after normalization check."""
        fresh_idx = self.class_names.index("Fresh_Apple")
        # Construct vector whose sum is 1.0 + 2e-16 (common float64 rounding).
        vec = np.zeros(len(self.class_names), dtype=np.float64)
        vec[fresh_idx] = 0.80
        vec[1:] = 0.20 / (len(self.class_names) - 1)
        vec[1] += 2e-16
        res_80 = self.inspector.inspect_prediction(vec)
        self.assertEqual(res_80.confidence_level, "High")
        self.assertEqual(res_80.quality_status, "PASS")

        vec60 = np.zeros(len(self.class_names), dtype=np.float64)
        vec60[fresh_idx] = 0.60
        vec60[1:] = 0.40 / (len(self.class_names) - 1)
        vec60[1] += 2e-16
        res_60 = self.inspector.inspect_prediction(vec60)
        self.assertEqual(res_60.confidence_level, "Medium")
        self.assertEqual(res_60.quality_status, "REVIEW")

    def test_inspect_prediction_full_result_and_formatting(self) -> None:
        fresh_idx = self.class_names.index("Fresh_Bellpepper")
        rotten_idx = self.class_names.index("Rotten_Bellpepper")
        probs = _make_one_hot_ish(
            len(self.class_names),
            target_idx=fresh_idx,
            target_prob=0.87,
            secondary_idx=rotten_idx,
            secondary_prob=0.09,
        )
        result = self.inspector.inspect_prediction(probs, source="bellpepper_sample.jpg")

        self.assertEqual(result.produce_type, "Bell Pepper")
        self.assertEqual(result.freshness, "Fresh")
        self.assertEqual(result.class_label, "Fresh_Bellpepper")
        self.assertAlmostEqual(result.confidence, 0.87, places=4)
        self.assertAlmostEqual(result.confidence_percent, 87.0, places=2)
        self.assertEqual(result.confidence_level, "High")
        self.assertEqual(result.quality_status, "PASS")
        self.assertEqual(result.source, "bellpepper_sample.jpg")
        self.assertEqual(len(result.top_predictions), 3)
        self.assertEqual(result.top_predictions[0].class_label, "Fresh_Bellpepper")
        self.assertEqual(result.top_predictions[1].class_label, "Rotten_Bellpepper")
        assert result.produce_freshness_scores is not None
        self.assertAlmostEqual(result.produce_freshness_scores["Fresh"], 0.87, places=4)
        self.assertAlmostEqual(result.produce_freshness_scores["Rotten"], 0.09, places=4)

        report_text = result.format_report()
        self.assertIn("Bell Pepper", report_text)
        self.assertIn("Fresh", report_text)
        self.assertIn("87.00%", report_text)
        self.assertIn("[PASS]", report_text)
        self.assertIn("bellpepper_sample.jpg", report_text)
        self.assertIn("Other produce 4.00%", report_text)

        parsed_json = json.loads(result.to_json())
        self.assertEqual(parsed_json["quality_status"], "PASS")
        self.assertEqual(parsed_json["produce_type"], "Bell Pepper")

    def test_convenience_function_and_label_mode(self) -> None:
        idx = self.class_names.index("Rotten_Orange")
        probs = _make_one_hot_ish(len(self.class_names), idx, 0.93)
        res = inspect_prediction(probs, source="orange.png")
        self.assertEqual(res.produce_type, "Orange")
        self.assertEqual(res.freshness, "Rotten")
        self.assertEqual(res.quality_status, "REJECT")

        label_res = self.inspector.inspect_label("Fresh_Cucumber", 0.75, source="cuc.jpg")
        self.assertEqual(label_res.produce_type, "Cucumber")
        self.assertEqual(label_res.class_index, self.class_names.index("Fresh_Cucumber"))
        self.assertEqual(label_res.quality_status, "REVIEW")

    def test_inspect_batch_and_save_json(self) -> None:
        batch = np.vstack(
            [
                _make_one_hot_ish(20, self.class_names.index("Fresh_Apple"), 0.95),
                _make_one_hot_ish(20, self.class_names.index("Rotten_Potato"), 0.85),
                _make_one_hot_ish(20, self.class_names.index("Fresh_Mango"), 0.50),
            ]
        )
        results = self.inspector.inspect_batch(
            batch,
            sources=["a.jpg", "p.jpg", "m.jpg"],
        )
        self.assertEqual([r.quality_status for r in results], ["PASS", "REJECT", "UNCERTAIN"])
        summary = self.inspector.format_batch_summary(results)
        self.assertIn("PASS: 1", summary)
        self.assertIn("REJECT: 1", summary)
        self.assertIn("UNCERTAIN: 1", summary)

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "results.json"
            saved_path = self.inspector.save_results(results, out_file)
            self.assertTrue(saved_path.is_file())
            data = json.loads(saved_path.read_text(encoding="utf-8"))
            self.assertEqual(data["total_inspections"], 3)
            self.assertEqual(len(data["results"]), 3)

    def test_cli_demo_and_prediction_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_json = tmp_dir / "demo.json"
            out_txt = tmp_dir / "demo.txt"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = main(
                    [
                        "--demo",
                        "--format",
                        "json",
                        "--output",
                        str(out_json),
                        "--text-output",
                        str(out_txt),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_txt.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["total_inspections"], 5)
            statuses = {item["quality_status"] for item in payload["results"]}
            self.assertEqual(statuses, {"PASS", "REVIEW", "REJECT", "UNCERTAIN"})

            pred_file = tmp_dir / "single_pred.json"
            probs = _make_one_hot_ish(20, self.class_names.index("Fresh_Tomato"), 0.84)
            pred_file.write_text(json.dumps(probs.tolist()), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                rc_file = main(["--prediction-file", str(pred_file), "--format", "json"])
            self.assertEqual(rc_file, 0)

            with contextlib.redirect_stdout(io.StringIO()):
                rc_label = main(["--class-label", "Rotten_Apple", "--confidence", "0.91", "--format", "json"])
            self.assertEqual(rc_label, 0)

    def test_cli_error_returns_nonzero(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            rc = main(["--prediction-file", "does_not_exist.json"])
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
