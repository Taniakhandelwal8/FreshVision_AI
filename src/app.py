"""FreshVision AI web interface & REST API with live CSV/PDF report downloads.

Connects the existing model inference, ``FoodQualityInspector`` (Task 3.2),
and ``report_generator`` (Task 3.3) into a single runnable local application
with zero extra third-party dependencies (uses Python's ``http.server``).

Endpoints:
    GET  /                         Interactive web UI for inspecting images &
                                   downloading CSV/PDF reports.
    GET  /api/health               Application & model readiness metadata.
    GET  /api/samples              Real sample images found in ``reports/``.
    GET  /api/inspections          All actual inspection records in history.
    POST /api/inspect              Inspect uploaded image(s) (multipart/form-data)
                                   or JSON payload (sample_image / probabilities).
    POST /api/inspections/clear    Clear stored inspection history.
    GET  /api/reports/csv          Download Excel-compatible CSV log (optional ?id=).
    POST /api/reports/csv          Download CSV log for supplied JSON records.
    GET  /api/reports/pdf          Download branded PDF report (optional ?id=, ?include_images=).
    POST /api/reports/pdf          Download PDF report for supplied JSON records.
    GET  /api/uploads/<name>       Serve stored uploaded thumbnail safely.
    GET  /api/sample-image/<name>  Serve real sample image from ``reports/`` safely.
"""

from __future__ import annotations

import argparse
import io
import json
import mimetypes
import re
import threading
import uuid
from datetime import datetime, timezone
from email.parser import BytesParser
from email.policy import default as default_email_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.food_quality_inspector import (
    DEFAULT_CLASS_NAMES_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    FoodQualityInspector,
    InspectionResult,
)
from src.report_generator import (
    PROJECT_NAME,
    PROJECT_SUBTITLE,
    ReportGenerationError,
    generate_csv_bytes,
    generate_pdf_bytes,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_HISTORY_PATH = DEFAULT_OUTPUT_DIR / "inspection_history.json"
DEFAULT_UPLOAD_DIR = DEFAULT_OUTPUT_DIR / "uploads"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per request
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename(original_name: str, fallback: str = "image.jpg") -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base = Path(original_name).name.strip()
    if not base:
        return fallback
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned or fallback


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _list_sample_images(reports_dir: Path = REPORTS_DIR) -> list[dict[str, str]]:
    """Return real produce sample images available inside ``reports/``."""
    if not reports_dir.is_dir():
        return []
    samples: list[dict[str, str]] = []
    for path in sorted(reports_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
            if "preview" in path.name.lower():
                samples.append(
                    {
                        "name": path.name,
                        "url": f"/api/sample-image/{path.name}",
                        "relative_path": f"reports/{path.name}",
                    }
                )
    return samples


def _parse_multipart_files(
    body: bytes,
    content_type: str,
) -> list[tuple[str, bytes]]:
    """Parse uploaded image file parts using stdlib ``email.parser``."""
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    message = BytesParser(policy=default_email_policy).parsebytes(header_bytes + body)
    if not message.is_multipart():
        raise ValueError("Expected multipart/form-data request body.")

    files: list[tuple[str, bytes]] = []
    for part in message.iter_parts():
        filename = part.get_filename()
        if not filename:
            continue
        payload = part.get_payload(decode=True)
        if not payload:
            continue
        files.append((filename, payload))
    return files


class InspectionStore:
    """Thread-safe persistent store for actual inspection history."""

    def __init__(
        self,
        history_path: Path | str = DEFAULT_HISTORY_PATH,
        upload_dir: Path | str = DEFAULT_UPLOAD_DIR,
    ) -> None:
        self.history_path = Path(history_path)
        self.upload_dir = Path(upload_dir)
        self._lock = threading.RLock()
        self._records: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self.history_path.is_file():
                self._records = []
                return
            try:
                data = json.loads(self.history_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("results"), list):
                    self._records = [r for r in data["results"] if isinstance(r, dict)]
                elif isinstance(data, list):
                    self._records = [r for r in data if isinstance(r, dict)]
                else:
                    self._records = []
            except (json.JSONDecodeError, OSError):
                self._records = []

    def _save(self) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "total_inspections": len(self._records),
            "updated_at": _utc_now().isoformat(),
            "results": self._records,
        }
        self.history_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _next_sequence(self) -> int:
        max_seq = len(self._records)
        for rec in self._records:
            insp_id = str(rec.get("inspection_id", ""))
            match = re.search(r"-(\d+)$", insp_id)
            if match:
                max_seq = max(max_seq, int(match.group(1)))
        return max_seq + 1

    def add_result(
        self,
        result: InspectionResult,
        *,
        image_path: Path | str | None = None,
        thumbnail_url: str | None = None,
    ) -> dict[str, Any]:
        """Assign an inspection ID, persist the result, and return the stored dict."""
        with self._lock:
            date_tag = _utc_now().strftime("%Y%m%d")
            inspection_id = f"FV-{date_tag}-{self._next_sequence():04d}"
            record = result.to_dict()
            record["inspection_id"] = inspection_id
            if image_path is not None:
                record["image_path"] = str(image_path)
            if thumbnail_url is not None:
                record["thumbnail_url"] = thumbnail_url
            self._records.append(record)
            self._save()
            return dict(record)

    def save_upload(self, original_name: str, data: bytes) -> tuple[str, Path, str]:
        """Validate and persist an uploaded image file for inspection & PDF thumbnails."""
        try:
            with Image.open(io.BytesIO(data)) as img:
                img.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Uploaded file '{original_name}' is not a valid image.") from exc

        safe_name = _safe_filename(original_name)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in ALLOWED_IMAGE_EXTENSIONS:
            suffix = ".jpg"
            safe_name = f"{Path(safe_name).stem}{suffix}"

        stored_name = f"{_utc_now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}_{safe_name}"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        dest = self.upload_dir / stored_name
        dest.write_bytes(data)
        return safe_name, dest, f"/api/uploads/{stored_name}"

    def list_records(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._records]

    def get_records(self, ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if not ids:
                return [dict(item) for item in self._records]
            wanted = {item.strip() for item in ids if item.strip()}
            return [
                dict(item)
                for item in self._records
                if str(item.get("inspection_id", "")) in wanted
            ]

    def clear(self) -> int:
        with self._lock:
            removed = len(self._records)
            self._records = []
            self._save()
            return removed


class ModelPredictor:
    """Lazy, thread-safe wrapper around the fine-tuned EfficientNet-B0 Keras model."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        class_names_path: Path | str = DEFAULT_CLASS_NAMES_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self.inspector = FoodQualityInspector(class_names_path=self.class_names_path)
        self._model: Any | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_available(self) -> bool:
        return self.model_path.is_file()

    def _ensure_model(self) -> Any:
        with self._lock:
            if self._model is None:
                if not self.model_path.is_file():
                    raise FileNotFoundError(f"Model file not found: {self.model_path}")
                import tensorflow as tf

                self._model = tf.keras.models.load_model(self.model_path, compile=False)
            return self._model

    def predict_image_file(self, image_path: Path, *, source_name: str) -> InspectionResult:
        """Preprocess an image file, run model.predict(), and inspect output."""
        model = self._ensure_model()
        input_shape = model.input_shape
        if isinstance(input_shape, list):
            input_shape = input_shape[0]
        target_h = int(input_shape[1]) if len(input_shape) == 4 and isinstance(input_shape[1], int) else 224
        target_w = int(input_shape[2]) if len(input_shape) == 4 and isinstance(input_shape[2], int) else 224

        with Image.open(image_path) as img:
            rgb = img.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
            arr = np.asarray(rgb, dtype=np.float32)

        batch = np.expand_dims(arr, axis=0)
        with self._lock:
            preds = model.predict(batch, verbose=0)
        return self.inspector.inspect_prediction(preds[0], source=source_name)


class FreshVisionApp:
    """Application context holding inspector, predictor, and history store."""

    def __init__(
        self,
        *,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        class_names_path: Path | str = DEFAULT_CLASS_NAMES_PATH,
        history_path: Path | str = DEFAULT_HISTORY_PATH,
        upload_dir: Path | str = DEFAULT_UPLOAD_DIR,
        reports_dir: Path | str = REPORTS_DIR,
        predictor_fn: Callable[[Path, str], InspectionResult] | None = None,
    ) -> None:
        self.reports_dir = Path(reports_dir)
        self.store = InspectionStore(history_path=history_path, upload_dir=upload_dir)
        self.predictor = ModelPredictor(model_path=model_path, class_names_path=class_names_path)
        self._custom_predictor_fn = predictor_fn

    def inspect_file(
        self,
        image_path: Path,
        *,
        source_name: str,
        thumbnail_url: str | None = None,
    ) -> dict[str, Any]:
        if self._custom_predictor_fn is not None:
            result = self._custom_predictor_fn(image_path, source_name)
        else:
            result = self.predictor.predict_image_file(image_path, source_name=source_name)
        return self.store.add_result(
            result,
            image_path=image_path,
            thumbnail_url=thumbnail_url,
        )

    def inspect_probability_vector(
        self,
        probabilities: Sequence[float],
        *,
        source_name: str = "api_prediction",
        from_logits: bool = False,
    ) -> dict[str, Any]:
        result = self.predictor.inspector.inspect_prediction(
            probabilities,
            source=source_name,
            from_logits=from_logits,
        )
        return self.store.add_result(result)


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FreshVision AI — Food Quality Inspection &amp; Reports</title>
  <style>
    :root {
      --primary: #1b5e20;
      --primary-hover: #144a19;
      --secondary: #2e7d32;
      --accent: #66bb6a;
      --bg: #f3f7f3;
      --card: #ffffff;
      --border: #d4dfd4;
      --text: #1f2933;
      --muted: #5f6c7b;
      --pass-fg: #1b5e20; --pass-bg: #e8f5e9;
      --review-fg: #8d5500; --review-bg: #fff8e1;
      --reject-fg: #b71c1c; --reject-bg: #ffebee;
      --uncertain-fg: #283593; --uncertain-bg: #e8eaf6;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: linear-gradient(135deg, var(--primary), var(--secondary));
      color: #fff;
      padding: 20px 28px;
      border-bottom: 4px solid var(--accent);
    }
    header .inner {
      max-width: 1120px;
      margin: 0 auto;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    header h1 { margin: 0; font-size: 1.6rem; letter-spacing: -0.01em; }
    header p { margin: 2px 0 0; font-size: 0.9rem; color: #e8f5e9; }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 12px;
      border-radius: 999px;
      background: rgba(255,255,255,0.16);
      font-size: 0.82rem;
      font-weight: 600;
    }
    main {
      max-width: 1120px;
      margin: 24px auto 48px;
      padding: 0 20px;
      display: grid;
      gap: 20px;
    }
    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      box-shadow: 0 2px 6px rgba(0,0,0,0.03);
    }
    .panel h2 {
      margin: 0 0 12px;
      font-size: 1.1rem;
      color: var(--primary);
    }
    .upload-row {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
    }
    input[type="file"] {
      flex: 1;
      min-width: 240px;
      padding: 10px 12px;
      border: 1.5px dashed var(--accent);
      border-radius: 8px;
      background: #f9fcf9;
      cursor: pointer;
    }
    button, a.btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 10px 16px;
      border-radius: 8px;
      border: 1px solid transparent;
      font-size: 0.9rem;
      font-weight: 600;
      text-decoration: none;
      cursor: pointer;
      transition: background 0.15s, opacity 0.15s;
    }
    button:disabled, a.btn.disabled {
      opacity: 0.45;
      pointer-events: none;
    }
    .btn-primary { background: var(--primary); color: #fff; }
    .btn-primary:hover { background: var(--primary-hover); }
    .btn-secondary { background: #fff; color: var(--primary); border-color: var(--primary); }
    .btn-secondary:hover { background: var(--pass-bg); }
    .btn-danger { background: #fff; color: var(--reject-fg); border-color: #ef9a9a; }
    .btn-danger:hover { background: var(--reject-bg); }
    .btn-sm { padding: 6px 11px; font-size: 0.8rem; }
    .samples {
      margin-top: 14px;
      padding-top: 14px;
      border-top: 1px solid #e6eee6;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      font-size: 0.86rem;
      color: var(--muted);
    }
    .status-msg {
      margin-top: 12px;
      padding: 10px 14px;
      border-radius: 8px;
      font-size: 0.88rem;
      display: none;
    }
    .status-msg.info { display: block; background: #e8f5e9; color: #1b5e20; border: 1px solid #a5d6a7; }
    .status-msg.error { display: block; background: #ffebee; color: #b71c1c; border: 1px solid #ef9a9a; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
      gap: 12px;
    }
    .kpi {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      text-align: center;
      background: #f9fcf9;
    }
    .kpi .label { font-size: 0.72rem; font-weight: 700; color: var(--muted); letter-spacing: 0.04em; }
    .kpi .value { font-size: 1.55rem; font-weight: 700; margin-top: 2px; color: var(--primary); }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 14px;
    }
    .toolbar-actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .records { display: grid; gap: 14px; }
    .record-card {
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      background: #fcfefc;
    }
    .record-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 10px 14px;
      background: #f4f8f4;
      border-bottom: 1px solid var(--border);
      gap: 10px;
      flex-wrap: wrap;
    }
    .record-title { font-weight: 700; color: var(--primary); font-size: 1rem; }
    .record-id { font-size: 0.8rem; color: var(--muted); margin-left: 6px; font-weight: 500; }
    .badge {
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 700;
      letter-spacing: 0.03em;
    }
    .badge-PASS { color: var(--pass-fg); background: var(--pass-bg); border: 1px solid #a5d6a7; }
    .badge-REVIEW { color: var(--review-fg); background: var(--review-bg); border: 1px solid #ffe082; }
    .badge-REJECT { color: var(--reject-fg); background: var(--reject-bg); border: 1px solid #ef9a9a; }
    .badge-UNCERTAIN { color: var(--uncertain-fg); background: var(--uncertain-bg); border: 1px solid #9fa8da; }
    .record-body {
      padding: 14px;
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 680px) {
      .record-body { grid-template-columns: 1fr; }
    }
    .meta-grid {
      display: grid;
      grid-template-columns: 150px 1fr;
      gap: 6px 12px;
      font-size: 0.88rem;
    }
    .meta-label { color: var(--muted); font-weight: 600; }
    .bar-track {
      width: 100%;
      max-width: 280px;
      height: 10px;
      background: #e4ebe4;
      border-radius: 999px;
      overflow: hidden;
      margin-top: 4px;
    }
    .bar-fill { height: 100%; border-radius: 999px; }
    .thumb {
      width: 120px;
      height: 120px;
      object-fit: cover;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #fff;
    }
    .card-actions {
      padding: 10px 14px;
      border-top: 1px solid #e6eee6;
      background: #fff;
      display: flex;
      justify-content: flex-end;
      gap: 8px;
      flex-wrap: wrap;
    }
    .empty {
      text-align: center;
      padding: 36px 16px;
      color: var(--muted);
      border: 1px dashed var(--border);
      border-radius: 10px;
      background: #fafcfa;
    }
  </style>
</head>
<body>
  <header>
    <div class="inner">
      <div>
        <h1>FreshVision AI</h1>
        <p>Intelligent Food Freshness Detection and Quality Inspection System</p>
      </div>
      <div class="pill" id="modelStatus">Loading status...</div>
    </div>
  </header>

  <main>
    <section class="panel">
      <h2>Inspect Produce Image</h2>
      <form id="inspectForm" class="upload-row">
        <input id="fileInput" type="file" name="files" accept="image/*" multiple required />
        <button id="inspectBtn" type="submit" class="btn-primary">Run Inspection</button>
      </form>
      <div id="samplesRow" class="samples" style="display:none;"></div>
      <div id="statusMsg" class="status-msg"></div>
    </section>

    <section class="panel">
      <div class="kpi-grid">
        <div class="kpi"><div class="label">TOTAL INSPECTED</div><div class="value" id="kpiTotal">0</div></div>
        <div class="kpi"><div class="label">PASS</div><div class="value" id="kpiPass" style="color:var(--pass-fg)">0</div></div>
        <div class="kpi"><div class="label">REVIEW</div><div class="value" id="kpiReview" style="color:var(--review-fg)">0</div></div>
        <div class="kpi"><div class="label">REJECT</div><div class="value" id="kpiReject" style="color:var(--reject-fg)">0</div></div>
        <div class="kpi"><div class="label">UNCERTAIN</div><div class="value" id="kpiUncertain" style="color:var(--uncertain-fg)">0</div></div>
      </div>
    </section>

    <section class="panel">
      <div class="toolbar">
        <h2 style="margin:0;">Inspection History &amp; Reports</h2>
        <div class="toolbar-actions">
          <a id="downloadCsvBtn" class="btn btn-secondary disabled" href="/api/reports/csv" download="freshvision_inspection_log.csv">Download CSV Log</a>
          <a id="downloadPdfBtn" class="btn btn-primary disabled" href="/api/reports/pdf?include_images=1" download="freshvision_inspection_report.pdf">Download PDF Report</a>
          <button id="clearBtn" type="button" class="btn-danger" disabled>Clear History</button>
        </div>
      </div>
      <div id="recordsContainer" class="records">
        <div class="empty">No inspections recorded yet. Upload a produce image above or inspect a project sample image to generate real results and downloadable CSV/PDF reports.</div>
      </div>
    </section>
  </main>

  <script>
    const statusColors = {
      PASS: "#1b5e20",
      REVIEW: "#8d5500",
      REJECT: "#b71c1c",
      UNCERTAIN: "#283593"
    };

    function escapeHtml(text) {
      const div = document.createElement("div");
      div.textContent = text == null ? "" : String(text);
      return div.innerHTML;
    }

    function showMessage(msg, type = "info") {
      const el = document.getElementById("statusMsg");
      el.className = "status-msg " + type;
      el.textContent = msg;
    }

    function renderRecords(records) {
      const counts = { PASS: 0, REVIEW: 0, REJECT: 0, UNCERTAIN: 0 };
      records.forEach(r => { if (counts[r.quality_status] !== undefined) counts[r.quality_status]++; });

      document.getElementById("kpiTotal").textContent = records.length;
      document.getElementById("kpiPass").textContent = counts.PASS;
      document.getElementById("kpiReview").textContent = counts.REVIEW;
      document.getElementById("kpiReject").textContent = counts.REJECT;
      document.getElementById("kpiUncertain").textContent = counts.UNCERTAIN;

      const hasRecords = records.length > 0;
      document.getElementById("downloadCsvBtn").classList.toggle("disabled", !hasRecords);
      document.getElementById("downloadPdfBtn").classList.toggle("disabled", !hasRecords);
      document.getElementById("clearBtn").disabled = !hasRecords;

      const container = document.getElementById("recordsContainer");
      if (!hasRecords) {
        container.innerHTML = '<div class="empty">No inspections recorded yet. Upload a produce image above or inspect a project sample image to generate real results and downloadable CSV/PDF reports.</div>';
        return;
      }

      container.innerHTML = records.slice().reverse().map(r => {
        const status = r.quality_status || "UNKNOWN";
        const barColor = statusColors[status] || "#37474f";
        const pct = typeof r.confidence_percent === "number" ? r.confidence_percent : 0;
        const freshSplit = r.produce_freshness_scores
          ? `Fresh ${(r.produce_freshness_scores.Fresh * 100).toFixed(2)}% | Rotten ${(r.produce_freshness_scores.Rotten * 100).toFixed(2)}%`
          : "N/A";
        const thumbHtml = r.thumbnail_url
          ? `<img class="thumb" src="${escapeHtml(r.thumbnail_url)}" alt="${escapeHtml(r.produce_type)}" />`
          : "";
        const idEnc = encodeURIComponent(r.inspection_id || "");
        return `
          <article class="record-card">
            <div class="record-head">
              <div>
                <span class="record-title">${escapeHtml(r.produce_type || "Unknown")}</span>
                <span class="record-id">${escapeHtml(r.inspection_id || "")}</span>
              </div>
              <span class="badge badge-${escapeHtml(status)}">${escapeHtml(status)}</span>
            </div>
            <div class="record-body">
              <div class="meta-grid">
                <div class="meta-label">Source Image</div><div>${escapeHtml(r.source || "N/A")}</div>
                <div class="meta-label">Freshness</div><div>${escapeHtml(r.freshness || "N/A")}</div>
                <div class="meta-label">Model Class</div><div>${escapeHtml(r.class_label || "N/A")}</div>
                <div class="meta-label">Confidence Score</div>
                <div>
                  ${pct.toFixed(2)}% (${escapeHtml(r.confidence_level || "N/A")})
                  <div class="bar-track"><div class="bar-fill" style="width:${Math.max(0, Math.min(100, pct))}%;background:${barColor};"></div></div>
                </div>
                <div class="meta-label">Inspection Result</div><div style="color:${barColor};font-weight:600;">${escapeHtml(r.status_label || "N/A")}</div>
                <div class="meta-label">Fresh / Rotten Split</div><div>${escapeHtml(freshSplit)}</div>
                <div class="meta-label">Recommended Action</div><div>${escapeHtml(r.recommended_action || "N/A")}</div>
                <div class="meta-label">Date &amp; Time</div><div>${escapeHtml((r.inspected_at || "").replace("T", " ").slice(0, 19) + " UTC")}</div>
              </div>
              ${thumbHtml}
            </div>
            <div class="card-actions">
              <a class="btn btn-secondary btn-sm" href="/api/reports/csv?id=${idEnc}" download="inspection_${idEnc}.csv">CSV Row</a>
              <a class="btn btn-primary btn-sm" href="/api/reports/pdf?id=${idEnc}&amp;include_images=1" download="inspection_${idEnc}.pdf">PDF Report</a>
            </div>
          </article>`;
      }).join("");
    }

    async function loadInitialState() {
      const [healthRes, samplesRes, inspRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/samples"),
        fetch("/api/inspections")
      ]);
      const health = await healthRes.json();
      document.getElementById("modelStatus").textContent =
        health.model_available ? `Model Ready • ${health.class_count} classes` : "Model file missing";

      const samples = await samplesRes.json();
      const samplesRow = document.getElementById("samplesRow");
      if (samples.samples && samples.samples.length > 0) {
        samplesRow.style.display = "flex";
        samplesRow.innerHTML = '<span>Or run live model inference on project sample image:</span>' +
          samples.samples.map(s =>
            `<button type="button" class="btn-secondary btn-sm" data-sample="${escapeHtml(s.name)}">Inspect ${escapeHtml(s.name)}</button>`
          ).join("");
        samplesRow.querySelectorAll("button[data-sample]").forEach(btn => {
          btn.addEventListener("click", () => inspectSample(btn.dataset.sample));
        });
      }

      const insp = await inspRes.json();
      renderRecords(insp.results || []);
    }

    async function inspectSample(sampleName) {
      showMessage(`Running live EfficientNet-B0 inference on ${sampleName}...`, "info");
      try {
        const res = await fetch("/api/inspect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sample_image: sampleName })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Inspection failed");
        renderRecords(data.all_results || []);
        const latest = (data.inspected || [])[0];
        if (latest) {
          showMessage(`Inspected ${sampleName}: ${latest.produce_type} (${latest.freshness}) — ${latest.confidence_percent.toFixed(2)}% [${latest.quality_status}]. CSV & PDF downloads updated.`, "info");
        }
      } catch (err) {
        showMessage(err.message, "error");
      }
    }

    document.getElementById("inspectForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const input = document.getElementById("fileInput");
      if (!input.files || input.files.length === 0) {
        showMessage("Please select at least one image file.", "error");
        return;
      }
      const btn = document.getElementById("inspectBtn");
      btn.disabled = true;
      showMessage(`Inspecting ${input.files.length} image(s) with FreshVision AI...`, "info");
      try {
        const formData = new FormData();
        for (const f of input.files) formData.append("files", f);
        const res = await fetch("/api/inspect", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Inspection failed");
        renderRecords(data.all_results || []);
        showMessage(`Successfully inspected ${data.inspected.length} image(s). Ready to download CSV or PDF report.`, "info");
        input.value = "";
      } catch (err) {
        showMessage(err.message, "error");
      } finally {
        btn.disabled = false;
      }
    });

    document.getElementById("clearBtn").addEventListener("click", async () => {
      if (!confirm("Clear all stored inspection records from this session?")) return;
      const res = await fetch("/api/inspections/clear", { method: "POST" });
      if (res.ok) {
        renderRecords([]);
        showMessage("Inspection history cleared.", "info");
      }
    });

    loadInitialState().catch(err => showMessage("Failed to load application state: " + err.message, "error"));
  </script>
</body>
</html>
"""


def _make_handler(app: FreshVisionApp) -> type[BaseHTTPRequestHandler]:
    class FreshVisionHandler(BaseHTTPRequestHandler):
        server_version = "FreshVisionAI/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep test output clean; CLI prints startup banner explicitly.
            pass

        def _send_bytes(
            self,
            status: int,
            data: bytes,
            content_type: str,
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for key, val in extra_headers.items():
                    self.send_header(key, val)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def _read_body(self) -> bytes:
            length_str = self.headers.get("Content-Length", "0")
            try:
                length = int(length_str)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc
            if length < 0 or length > MAX_UPLOAD_BYTES:
                raise ValueError(f"Request body exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
            return self.rfile.read(length) if length > 0 else b""

        def _serve_image_file(self, directory: Path, raw_name: str) -> None:
            safe_name = Path(unquote(raw_name)).name
            if not safe_name or safe_name != unquote(raw_name):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid filename."})
                return
            candidate = (directory / safe_name).resolve()
            root = directory.resolve()
            if root not in candidate.parents or not candidate.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Image not found."})
                return
            mime_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
            self._send_bytes(HTTPStatus.OK, candidate.read_bytes(), mime_type)

        def _handle_csv_download(self, records: Sequence[dict[str, Any]], filename: str) -> None:
            if not records:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "No inspection results available to export as CSV."},
                )
                return
            try:
                csv_bytes = generate_csv_bytes(records)
            except (ValueError, TypeError, ReportGenerationError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_bytes(
                HTTPStatus.OK,
                csv_bytes,
                "text/csv; charset=utf-8",
                extra_headers={
                    "Content-Disposition": f'attachment; filename="{filename}"',
                    "X-Content-Type-Options": "nosniff",
                },
            )

        def _handle_pdf_download(
            self,
            records: Sequence[dict[str, Any]],
            filename: str,
            *,
            include_images: bool,
            report_title: str = "Food Quality Inspection Report",
        ) -> None:
            if not records:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "No inspection results available to export as PDF."},
                )
                return
            try:
                pdf_bytes = generate_pdf_bytes(
                    records,
                    report_title=report_title,
                    include_images=include_images,
                )
            except (ValueError, TypeError, ReportGenerationError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_bytes(
                HTTPStatus.OK,
                pdf_bytes,
                "application/pdf",
                extra_headers={
                    "Content-Disposition": f'attachment; filename="{filename}"',
                    "X-Content-Type-Options": "nosniff",
                },
            )

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path == "/":
                self._send_bytes(
                    HTTPStatus.OK,
                    INDEX_HTML.encode("utf-8"),
                    "text/html; charset=utf-8",
                )
                return

            if path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "project": PROJECT_NAME,
                        "subtitle": PROJECT_SUBTITLE,
                        "model_available": app.predictor.model_available,
                        "model_loaded": app.predictor.is_loaded,
                        "class_count": len(app.predictor.inspector.class_names),
                        "inspection_count": len(app.store.list_records()),
                    },
                )
                return

            if path == "/api/samples":
                self._send_json(
                    HTTPStatus.OK,
                    {"samples": _list_sample_images(app.reports_dir)},
                )
                return

            if path == "/api/inspections":
                records = app.store.list_records()
                self._send_json(
                    HTTPStatus.OK,
                    {"total_inspections": len(records), "results": records},
                )
                return

            if path.startswith("/api/uploads/"):
                self._serve_image_file(app.store.upload_dir, path[len("/api/uploads/") :])
                return

            if path.startswith("/api/sample-image/"):
                self._serve_image_file(app.reports_dir, path[len("/api/sample-image/") :])
                return

            if path in ("/api/reports/csv", "/api/reports/pdf"):
                raw_ids = query.get("id", [])
                if "ids" in query:
                    for item in query["ids"]:
                        raw_ids.extend(item.split(","))
                filtered_ids = [i.strip() for i in raw_ids if i.strip()]
                records = app.store.get_records(filtered_ids or None)
                if filtered_ids and not records:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": f"No inspection record found for id(s): {', '.join(filtered_ids)}"},
                    )
                    return

                if path == "/api/reports/csv":
                    filename = (
                        f"freshvision_{_safe_filename(filtered_ids[0])}.csv"
                        if len(filtered_ids) == 1
                        else "freshvision_inspection_log.csv"
                    )
                    self._handle_csv_download(records, filename)
                else:
                    inc_flag = query.get("include_images", ["1"])[0].lower()
                    include_images = inc_flag not in ("0", "false", "no")
                    filename = (
                        f"freshvision_{_safe_filename(filtered_ids[0])}.pdf"
                        if len(filtered_ids) == 1
                        else "freshvision_inspection_report.pdf"
                    )
                    self._handle_pdf_download(records, filename, include_images=include_images)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_body()
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/inspections/clear":
                removed = app.store.clear()
                self._send_json(HTTPStatus.OK, {"cleared": removed, "results": []})
                return

            if path == "/api/inspect":
                content_type = self.headers.get("Content-Type", "")
                inspected: list[dict[str, Any]] = []
                try:
                    if content_type.lower().startswith("multipart/form-data"):
                        files = _parse_multipart_files(body, content_type)
                        if not files:
                            raise ValueError("No image files found in upload request.")
                        for orig_name, file_bytes in files:
                            safe_name, saved_path, thumb_url = app.store.save_upload(
                                orig_name,
                                file_bytes,
                            )
                            record = app.inspect_file(
                                saved_path,
                                source_name=safe_name,
                                thumbnail_url=thumb_url,
                            )
                            inspected.append(record)
                    else:
                        payload = json.loads(body.decode("utf-8")) if body else {}
                        if "sample_image" in payload:
                            sample_name = Path(str(payload["sample_image"])).name
                            sample_path = (app.reports_dir / sample_name).resolve()
                            if (
                                app.reports_dir.resolve() not in sample_path.parents
                                or not sample_path.is_file()
                            ):
                                raise FileNotFoundError(
                                    f"Sample image not found in reports/: {sample_name}"
                                )
                            inspected.append(
                                app.inspect_file(
                                    sample_path,
                                    source_name=f"reports/{sample_name}",
                                    thumbnail_url=f"/api/sample-image/{sample_name}",
                                )
                            )
                        elif "probabilities" in payload:
                            inspected.append(
                                app.inspect_probability_vector(
                                    payload["probabilities"],
                                    source_name=str(payload.get("source") or "api_prediction"),
                                    from_logits=bool(payload.get("from_logits", False)),
                                )
                            )
                        else:
                            raise ValueError(
                                "Provide multipart image upload(s), or JSON with "
                                "'sample_image' or 'probabilities'."
                            )
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                except (ValueError, json.JSONDecodeError, TypeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                    return

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "inspected": inspected,
                        "total_inspections": len(app.store.list_records()),
                        "all_results": app.store.list_records(),
                    },
                )
                return

            if path in ("/api/reports/csv", "/api/reports/pdf"):
                try:
                    payload = json.loads(body.decode("utf-8")) if body else {}
                except json.JSONDecodeError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                    return

                if isinstance(payload, dict) and isinstance(payload.get("results"), list):
                    records = payload["results"]
                elif isinstance(payload, list):
                    records = payload
                else:
                    records = app.store.list_records()

                if path == "/api/reports/csv":
                    self._handle_csv_download(records, "freshvision_inspection_log.csv")
                else:
                    include_images = bool(payload.get("include_images", True)) if isinstance(payload, dict) else True
                    title = (
                        str(payload.get("title") or "Food Quality Inspection Report")
                        if isinstance(payload, dict)
                        else "Food Quality Inspection Report"
                    )
                    self._handle_pdf_download(
                        records,
                        "freshvision_inspection_report.pdf",
                        include_images=include_images,
                        report_title=title,
                    )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

    return FreshVisionHandler


def create_server(
    app: FreshVisionApp,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a threaded HTTP server serving the FreshVision AI app."""
    return ThreadingHTTPServer((host, port), _make_handler(app))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FreshVision AI - Local Web UI & API with CSV/PDF Report Downloads"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to Keras model (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=DEFAULT_HISTORY_PATH,
        help=f"Path to inspection history JSON store (default: {DEFAULT_HISTORY_PATH}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    app = FreshVisionApp(model_path=args.model, history_path=args.history)
    server = create_server(app, host=args.host, port=args.port)
    print(f"{PROJECT_NAME} server running at http://{args.host}:{server.server_address[1]}/")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
