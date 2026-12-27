"""Unit and integration tests for Task 3.3: src/report_generator.py."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.food_quality_inspector import (  # noqa: E402
    FoodQualityInspector,
    _build_demo_predictions,
)
from src.report_generator import (  # noqa: E402
    CSV_FIELDNAMES,
    PROJECT_NAME,
    ReportGenerationError,
    export_inspection_reports,
    generate_csv_bytes,
    generate_csv_log,
    generate_pdf_bytes,
    generate_pdf_report,
    load_inspection_records_from_json,
    main,
)


def _sample_inspection_results():
    inspector = FoodQualityInspector()
    preds, sources = _build_demo_predictions(inspector.class_names)
    return inspector.inspect_batch(preds, sources=sources)


class TestCSVInspectionLogGeneration(unittest.TestCase):
    """Tests for Subtask 3.3.1: Excel-compatible CSV inspection log generation."""

    def test_csv_has_utf8_bom_crlf_and_expected_columns(self) -> None:
        results = _sample_inspection_results()
        csv_bytes = generate_csv_bytes(results)

        # UTF-8 BOM ensures clean opening in Microsoft Excel
        self.assertTrue(csv_bytes.startswith(b"\xef\xbb\xbf"))
        # CRLF line endings (RFC 4180 / Excel standard)
        self.assertIn(b"\r\n", csv_bytes)

        text = csv_bytes.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text, newline=""))
        self.assertEqual(tuple(reader.fieldnames or ()), CSV_FIELDNAMES)

        rows = list(reader)
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["inspection_id"].split("-")[0], "FV")
        self.assertEqual(rows[0]["food_item"], "Apple")
        self.assertEqual(rows[0]["freshness_classification"], "Fresh")
        self.assertEqual(rows[0]["quality_status"], "PASS")
        self.assertEqual(rows[0]["confidence_percent"], "94.00")
        self.assertEqual(rows[0]["inspection_result"], "Fresh - Good Quality")
        self.assertEqual(rows[1]["quality_status"], "REJECT")
        self.assertEqual(rows[2]["food_item"], "Bell Pepper")
        self.assertEqual(rows[4]["quality_status"], "UNCERTAIN")

    def test_csv_append_mode_keeps_single_header_and_increments_ids(self) -> None:
        results = _sample_inspection_results()
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "log.csv"
            generate_csv_log(results[:2], csv_path)
            generate_csv_log(results[2:4], csv_path, append=True)

            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(len(rows), 4)
            ids = [row["inspection_id"] for row in rows]
            self.assertTrue(ids[0].endswith("-0001"))
            self.assertTrue(ids[1].endswith("-0002"))
            self.assertTrue(ids[2].endswith("-0003"))
            self.assertTrue(ids[3].endswith("-0004"))

    def test_csv_handles_missing_values_and_formula_injection(self) -> None:
        sparse_records = [
            {
                "produce_type": "Tomato",
                "freshness": "Rotten",
                "quality_status": "REJECT",
            },
            {
                "source": "=CMD|' /C calc'!A0",
                "produce_type": "+Mango",
                "freshness": "Fresh",
                "quality_status": "REVIEW",
                "confidence": 0.65,
                "status_label": "@Check",
            },
        ]
        csv_bytes = generate_csv_bytes(sparse_records)
        rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"), newline="")))

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["source"], "N/A")
        self.assertEqual(rows[0]["confidence_score"], "")
        self.assertEqual(rows[0]["confidence_percent"], "")
        self.assertEqual(rows[0]["inspection_result"], "N/A")
        # Spreadsheet formula characters must be neutralized with leading apostrophe
        self.assertTrue(rows[1]["source"].startswith("'="))
        self.assertTrue(rows[1]["food_item"].startswith("'+"))
        self.assertTrue(rows[1]["inspection_result"].startswith("'@"))

    def test_csv_validation_and_file_errors(self) -> None:
        results = _sample_inspection_results()
        with self.assertRaises(ValueError):
            generate_csv_bytes([])
        with self.assertRaises(TypeError):
            generate_csv_bytes("invalid")  # type: ignore[arg-type]
        with tempfile.TemporaryDirectory() as tmp:
            bad_ext = Path(tmp) / "log.txt"
            with self.assertRaises(ValueError):
                generate_csv_log(results[:1], bad_ext)
            # Writing to a directory path named foo.csv triggers ReportGenerationError
            dir_as_file = Path(tmp) / "folder.csv"
            dir_as_file.mkdir()
            with self.assertRaises(ReportGenerationError):
                generate_csv_log(results[:1], dir_as_file)


class TestPDFInspectionReportGeneration(unittest.TestCase):
    """Tests for Subtask 3.3.2: Professional downloadable PDF report generation."""

    def test_pdf_bytes_valid_and_contains_required_details(self) -> None:
        results = _sample_inspection_results()
        pdf_bytes = generate_pdf_bytes(results)

        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 2000)

        reader = PdfReader(io.BytesIO(pdf_bytes))
        self.assertGreaterEqual(len(reader.pages), 2)
        full_text = "\n".join(page.extract_text() or "" for page in reader.pages)

        self.assertIn(PROJECT_NAME, full_text)
        self.assertIn("Food Quality Inspection Report", full_text)
        self.assertIn("Apple", full_text)
        self.assertIn("Bell Pepper", full_text)
        self.assertIn("Tomato", full_text)
        self.assertIn("Fresh", full_text)
        self.assertIn("Rotten", full_text)
        self.assertIn("94.00%", full_text)
        self.assertIn("89.00%", full_text)
        self.assertIn("PASS", full_text)
        self.assertIn("REVIEW", full_text)
        self.assertIn("REJECT", full_text)
        self.assertIn("UNCERTAIN", full_text)
        self.assertIn("Fresh - Good Quality", full_text)
        self.assertIn("Rotten - Poor Quality", full_text)
        self.assertIn("Page 1 of", full_text)

    def test_pdf_with_embedded_thumbnail_and_special_xml_chars(self) -> None:
        live_json = PROJECT_ROOT / "outputs" / "task_3_2_live_inference_results.json"
        if live_json.is_file():
            records = load_inspection_records_from_json(live_json)
        else:
            records = [
                {
                    "source": "reports/preprocessing_preview.jpg",
                    "produce_type": "Apple",
                    "freshness": "Fresh",
                    "quality_status": "PASS",
                    "confidence": 0.93,
                    "status_label": "Fresh & Crisp <Verified>",
                    "recommended_action": "Safe > 90% confidence.",
                }
            ]
        # Ensure special XML chars are safely escaped in a second record
        records = list(records) + [
            {
                "produce_type": "Orange & Lemon",
                "freshness": "Fresh",
                "quality_status": "REVIEW",
                "confidence": None,
                "status_label": "Check <Skin & Color>",
                "recommended_action": "Inspect manually.",
            }
        ]

        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "report_with_images.pdf"
            out = generate_pdf_report(records, pdf_path, include_images=True)
            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 5000)

            reader = PdfReader(str(out))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            self.assertIn(PROJECT_NAME, text)
            self.assertIn("Orange & Lemon", text)
            self.assertIn("Check <Skin & Color>", text)
            self.assertIn("N/A", text)

    def test_pdf_validation_and_file_errors(self) -> None:
        results = _sample_inspection_results()
        with self.assertRaises(ValueError):
            generate_pdf_bytes([])
        with tempfile.TemporaryDirectory() as tmp:
            bad_ext = Path(tmp) / "report.doc"
            with self.assertRaises(ValueError):
                generate_pdf_report(results[:1], bad_ext)


class TestExportWorkflowAndCLI(unittest.TestCase):
    """Integration tests reusing Task 3.2 workflow and CLI."""

    def test_export_both_and_cli_modes(self) -> None:
        results = _sample_inspection_results()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_file = tmp_dir / "combined.csv"
            pdf_file = tmp_dir / "combined.pdf"
            paths = export_inspection_reports(
                results,
                csv_path=csv_file,
                pdf_path=pdf_file,
                include_images=False,
            )
            self.assertTrue(paths["csv"].is_file())
            self.assertTrue(paths["pdf"].is_file())

            with self.assertRaises(ValueError):
                export_inspection_reports(results)

            # CLI --demo mode
            demo_csv = tmp_dir / "demo.csv"
            demo_pdf = tmp_dir / "demo.pdf"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_demo = main(
                    [
                        "--demo",
                        "--csv-output",
                        str(demo_csv),
                        "--pdf-output",
                        str(demo_pdf),
                    ]
                )
            self.assertEqual(rc_demo, 0)
            self.assertTrue(demo_csv.is_file())
            self.assertTrue(demo_pdf.is_file())

            # CLI --input mode with JSON file
            input_json = tmp_dir / "input.json"
            input_json.write_text(
                json.dumps({"results": [results[0].to_dict()]}),
                encoding="utf-8",
            )
            in_csv = tmp_dir / "from_json.csv"
            in_pdf = tmp_dir / "from_json.pdf"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_in = main(
                    [
                        "--input",
                        str(input_json),
                        "--csv-output",
                        str(in_csv),
                        "--pdf-output",
                        str(in_pdf),
                    ]
                )
            self.assertEqual(rc_in, 0)
            self.assertTrue(in_csv.is_file())
            self.assertTrue(in_pdf.is_file())

            # CLI missing file returns nonzero
            with contextlib.redirect_stderr(io.StringIO()):
                rc_err = main(["--input", str(tmp_dir / "missing.json")])
            self.assertEqual(rc_err, 1)


if __name__ == "__main__":
    unittest.main()
