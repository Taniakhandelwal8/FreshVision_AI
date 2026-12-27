"""End-to-end integration tests for Task 3.3 live app, API downloads, and CLI."""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app import FreshVisionApp, create_server  # noqa: E402
from src.food_quality_inspector import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    FoodQualityInspector,
    main as inspector_main,
)
from src.report_generator import CSV_FIELDNAMES, PROJECT_NAME  # noqa: E402

SAMPLE_RED_APPLE = PROJECT_ROOT / "reports" / "preprocessing_preview.jpg"
SAMPLE_GREEN_APPLE = PROJECT_ROOT / "reports" / "augmentation_preview.jpg"


def _encode_multipart(fields: list[tuple[str, str, bytes, str]]) -> tuple[bytes, str]:
    """Encode ``(field_name, filename, content, mime)`` as multipart/form-data."""
    boundary = "----FreshVisionTestBoundary7MA4YWxkTrZu0gW"
    chunks: list[bytes] = []
    for field_name, filename, content, mime in fields:
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode(
                "utf-8"
            )
        )
        chunks.append(f"Content-Type: {mime}\r\n\r\n".encode("utf-8"))
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _http_request(
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urlopen(req, timeout=60) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except HTTPError as exc:
        body = exc.read()
        headers_dict = dict(exc.headers.items())
        code = exc.code
        exc.close()
        return code, headers_dict, body


@unittest.skipUnless(
    DEFAULT_MODEL_PATH.is_file() and SAMPLE_RED_APPLE.is_file() and SAMPLE_GREEN_APPLE.is_file(),
    "Saved model or sample images unavailable.",
)
class TestLiveAppAndDownloads(unittest.TestCase):
    """Verify full workflow: real model inference -> UI/API -> CSV & PDF downloads."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        tmp_dir = Path(cls._tmp.name)
        cls.app = FreshVisionApp(
            model_path=DEFAULT_MODEL_PATH,
            history_path=tmp_dir / "inspection_history.json",
            upload_dir=tmp_dir / "uploads",
        )
        cls.server = create_server(cls.app, host="127.0.0.1", port=0)
        port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{port}"
        cls._thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls._thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls._thread.join(timeout=5)
        cls._tmp.cleanup()

    def setUp(self) -> None:
        _http_request(f"{self.base_url}/api/inspections/clear", method="POST")

    def test_ui_health_samples_and_empty_download_errors(self) -> None:
        status, headers, html = _http_request(f"{self.base_url}/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        html_text = html.decode("utf-8")
        self.assertIn(PROJECT_NAME, html_text)
        self.assertIn("/api/reports/csv", html_text)
        self.assertIn("/api/reports/pdf", html_text)

        status, _, health_raw = _http_request(f"{self.base_url}/api/health")
        self.assertEqual(status, 200)
        health = json.loads(health_raw)
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["model_available"])
        self.assertEqual(health["class_count"], 20)

        status, _, samples_raw = _http_request(f"{self.base_url}/api/samples")
        self.assertEqual(status, 200)
        names = [s["name"] for s in json.loads(samples_raw)["samples"]]
        self.assertIn("preprocessing_preview.jpg", names)

        # Downloads return HTTP 400 clearly when no inspection data exists yet
        status_csv, _, _ = _http_request(f"{self.base_url}/api/reports/csv")
        self.assertEqual(status_csv, 400)
        status_pdf, _, _ = _http_request(f"{self.base_url}/api/reports/pdf")
        self.assertEqual(status_pdf, 400)

    def test_live_upload_and_sample_inspection_csv_pdf_downloads(self) -> None:
        # 1. Real multipart image upload (red apple) -> live TensorFlow inference
        body, content_type = _encode_multipart(
            [("files", "fresh_red_apple.jpg", SAMPLE_RED_APPLE.read_bytes(), "image/jpeg")]
        )
        status, _, raw = _http_request(
            f"{self.base_url}/api/inspect",
            method="POST",
            data=body,
            headers={"Content-Type": content_type},
        )
        self.assertEqual(status, 200)
        payload = json.loads(raw)
        self.assertEqual(len(payload["inspected"]), 1)
        rec1 = payload["inspected"][0]
        self.assertEqual(rec1["produce_type"], "Apple")
        self.assertEqual(rec1["freshness"], "Fresh")
        self.assertEqual(rec1["quality_status"], "PASS")
        self.assertEqual(rec1["source"], "fresh_red_apple.jpg")
        self.assertTrue(rec1["inspection_id"].startswith("FV-"))
        self.assertGreater(rec1["confidence_percent"], 80.0)

        # Verify uploaded thumbnail serves properly
        thumb_status, thumb_headers, thumb_bytes = _http_request(
            f"{self.base_url}{rec1['thumbnail_url']}"
        )
        self.assertEqual(thumb_status, 200)
        self.assertIn("image/", thumb_headers.get("Content-Type", ""))
        self.assertGreater(len(thumb_bytes), 1000)

        # 2. Second real inspection via project sample endpoint (green apple)
        status2, _, raw2 = _http_request(
            f"{self.base_url}/api/inspect",
            method="POST",
            data=json.dumps({"sample_image": "augmentation_preview.jpg"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status2, 200)
        rec2 = json.loads(raw2)["inspected"][0]
        self.assertEqual(rec2["produce_type"], "Apple")
        self.assertEqual(rec2["freshness"], "Fresh")
        self.assertEqual(rec2["quality_status"], "PASS")
        self.assertNotEqual(rec1["inspection_id"], rec2["inspection_id"])

        # 3. Download full CSV log and verify headers, BOM, CRLF & real data
        csv_status, csv_headers, csv_bytes = _http_request(f"{self.base_url}/api/reports/csv")
        self.assertEqual(csv_status, 200)
        self.assertIn("text/csv", csv_headers.get("Content-Type", ""))
        self.assertIn("attachment", csv_headers.get("Content-Disposition", ""))
        self.assertTrue(csv_bytes.startswith(b"\xef\xbb\xbf"))
        self.assertIn(b"\r\n", csv_bytes)

        rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"), newline="")))
        self.assertEqual(tuple(rows[0].keys()), CSV_FIELDNAMES)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["inspection_id"], rec1["inspection_id"])
        self.assertEqual(rows[0]["source"], "fresh_red_apple.jpg")
        self.assertEqual(rows[0]["food_item"], "Apple")
        self.assertEqual(rows[0]["confidence_percent"], f"{rec1['confidence_percent']:.2f}")
        self.assertEqual(rows[1]["inspection_id"], rec2["inspection_id"])
        self.assertEqual(rows[1]["source"], "reports/augmentation_preview.jpg")

        # 4. Download full PDF report with embedded images and verify contents
        pdf_status, pdf_headers, pdf_bytes = _http_request(
            f"{self.base_url}/api/reports/pdf?include_images=1"
        )
        self.assertEqual(pdf_status, 200)
        self.assertIn("application/pdf", pdf_headers.get("Content-Type", ""))
        self.assertIn("attachment", pdf_headers.get("Content-Disposition", ""))
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 10000)

        reader = PdfReader(io.BytesIO(pdf_bytes))
        self.assertEqual(len(reader.pages), 2)
        full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        self.assertIn(PROJECT_NAME, full_text)
        self.assertIn(rec1["inspection_id"], full_text)
        self.assertIn(rec2["inspection_id"], full_text)
        self.assertIn("fresh_red_apple.jpg", full_text)
        self.assertIn(f"{rec1['confidence_percent']:.2f}%", full_text)
        self.assertIn(f"{rec2['confidence_percent']:.2f}%", full_text)
        self.assertIn("PASS", full_text)
        # Verify real embedded thumbnail image objects exist in PDF pages
        self.assertGreaterEqual(len(reader.pages[0].images), 1)
        self.assertGreaterEqual(len(reader.pages[1].images), 1)

        # 5. Single-record CSV & PDF downloads by inspection_id
        s_csv_status, _, s_csv_bytes = _http_request(
            f"{self.base_url}/api/reports/csv?id={rec2['inspection_id']}"
        )
        self.assertEqual(s_csv_status, 200)
        s_rows = list(csv.DictReader(io.StringIO(s_csv_bytes.decode("utf-8-sig"), newline="")))
        self.assertEqual(len(s_rows), 1)
        self.assertEqual(s_rows[0]["inspection_id"], rec2["inspection_id"])

        s_pdf_status, _, s_pdf_bytes = _http_request(
            f"{self.base_url}/api/reports/pdf?id={rec2['inspection_id']}&include_images=1"
        )
        self.assertEqual(s_pdf_status, 200)
        s_reader = PdfReader(io.BytesIO(s_pdf_bytes))
        self.assertEqual(len(s_reader.pages), 1)
        s_text = s_reader.pages[0].extract_text() or ""
        self.assertIn(rec2["inspection_id"], s_text)
        self.assertNotIn(rec1["inspection_id"], s_text)

    def test_error_handling_and_path_traversal_protection(self) -> None:
        # Unknown ID returns 404
        status, _, _ = _http_request(f"{self.base_url}/api/reports/csv?id=FV-DOES-NOT-EXIST")
        self.assertEqual(status, 404)
        status, _, _ = _http_request(f"{self.base_url}/api/reports/pdf?id=FV-DOES-NOT-EXIST")
        self.assertEqual(status, 404)

        # Corrupt image upload returns 400
        body, content_type = _encode_multipart(
            [("files", "corrupt.jpg", b"not-an-image", "image/jpeg")]
        )
        status, _, err_raw = _http_request(
            f"{self.base_url}/api/inspect",
            method="POST",
            data=body,
            headers={"Content-Type": content_type},
        )
        self.assertEqual(status, 400)
        self.assertIn("not a valid image", json.loads(err_raw)["error"])

        # Path traversal attempt blocked
        status, _, _ = _http_request(f"{self.base_url}/api/uploads/..%2F..%2FREADME.md")
        self.assertIn(status, (400, 404))

        # POST /api/reports/csv and /api/reports/pdf with explicit records
        sample_rec = FoodQualityInspector().inspect_label(
            "Rotten_Tomato", 0.91, source="tomato.jpg"
        ).to_dict()
        post_body = json.dumps({"results": [sample_rec], "include_images": False}).encode("utf-8")
        c_status, _, c_bytes = _http_request(
            f"{self.base_url}/api/reports/csv",
            method="POST",
            data=post_body,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(c_status, 200)
        self.assertIn(b"Rotten_Tomato", c_bytes)

        p_status, _, p_bytes = _http_request(
            f"{self.base_url}/api/reports/pdf",
            method="POST",
            data=post_body,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(p_status, 200)
        self.assertTrue(p_bytes.startswith(b"%PDF-"))

    def test_cli_live_image_inspection_exports_csv_and_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_out = tmp_dir / "cli_live.csv"
            pdf_out = tmp_dir / "cli_live.pdf"
            rc = inspector_main(
                [
                    "--image",
                    str(SAMPLE_RED_APPLE),
                    str(SAMPLE_GREEN_APPLE),
                    "--csv-output",
                    str(csv_out),
                    "--pdf-output",
                    str(pdf_out),
                    "--include-images",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(csv_out.is_file())
            self.assertTrue(pdf_out.is_file())

            with csv_out.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["food_item"], "Apple")
            self.assertEqual(rows[0]["quality_status"], "PASS")

            reader = PdfReader(str(pdf_out))
            self.assertEqual(len(reader.pages), 2)
            self.assertGreaterEqual(len(reader.pages[0].images), 1)


if __name__ == "__main__":
    unittest.main()
