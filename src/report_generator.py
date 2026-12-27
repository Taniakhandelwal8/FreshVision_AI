"""CSV and PDF inspection report generation for FreshVision AI (Task 3.3).

Subtask 3.3.1: CSV Inspection Log Generation
    - Generates Excel-compatible UTF-8-with-BOM CSV logs (``utf-8-sig`` and
      CRLF line endings).
    - Supports single-record export, batch export, append mode, and in-memory
      downloadable byte generation.

Subtask 3.3.2: PDF Inspection Report Generation
    - Generates clean, downloadable A4 PDF reports branded with
      ``FreshVision AI`` using ReportLab.
    - Supports summary KPI cards, overview table, detailed per-item cards with
      confidence bars, optional thumbnail images, top predictions, and page
      footers ("Page X of Y").

Reuses ``InspectionResult`` and workflow outputs from
``src/food_quality_inspector.py`` without modifying existing modules.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from xml.sax.saxutils import escape as xml_escape

from src.food_quality_inspector import (
    DEFAULT_OUTPUT_DIR,
    FoodQualityInspector,
    InspectionResult,
    _build_demo_predictions,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_NAME = "FreshVision AI"
PROJECT_SUBTITLE = "Intelligent Food Freshness Detection and Quality Inspection System"

DEFAULT_CSV_FILENAME = "inspection_log.csv"
DEFAULT_PDF_FILENAME = "inspection_report.pdf"

CSV_FIELDNAMES: tuple[str, ...] = (
    "inspection_id",
    "date_time",
    "source",
    "food_item",
    "model_class",
    "freshness_classification",
    "quality_status",
    "confidence_score",
    "confidence_percent",
    "confidence_level",
    "inspection_result",
    "recommended_action",
    "fresh_probability_percent",
    "rotten_probability_percent",
)

# Color palette (FreshVision AI brand theme)
COLOR_PRIMARY = "#1B5E20"      # Deep forest green
COLOR_SECONDARY = "#2E7D32"    # Medium emerald
COLOR_ACCENT = "#66BB6A"       # Fresh leaf accent
COLOR_LIGHT_BG = "#F4F8F4"     # Soft green-tinted surface
COLOR_CARD_BG = "#FAFCFA"      # Subtle card fill
COLOR_BORDER = "#D0DCD0"       # Muted border
COLOR_TEXT = "#1F2933"         # Charcoal body text
COLOR_MUTED = "#5F6C7B"        # Secondary text

STATUS_COLORS: dict[str, tuple[str, str]] = {
    # status -> (foreground_hex, soft_background_hex)
    "PASS": ("#1B5E20", "#E8F5E9"),
    "REVIEW": ("#8D5500", "#FFF8E1"),
    "REJECT": ("#B71C1C", "#FFEBEE"),
    "UNCERTAIN": ("#283593", "#E8EAF6"),
}

DEFAULT_STATUS_COLOR = ("#37474F", "#ECEFF1")


class ReportGenerationError(RuntimeError):
    """Raised when a CSV or PDF inspection report cannot be generated."""


@dataclass(frozen=True)
class NormalizedInspectionRecord:
    """Canonical representation of an inspection entry for CSV/PDF export."""

    inspection_id: str
    date_time: str
    source: str
    food_item: str
    model_class: str
    freshness_classification: str
    quality_status: str
    confidence_score: float | None
    confidence_percent: float | None
    confidence_level: str
    inspection_result: str
    recommended_action: str
    fresh_probability_percent: float | None
    rotten_probability_percent: float | None
    top_predictions: tuple[dict[str, Any], ...] = ()
    image_path: str | None = None

    def to_csv_row(self) -> dict[str, Any]:
        """Convert this record to a sanitized, Excel-friendly CSV row dict."""
        return {
            "inspection_id": _sanitize_csv_text(self.inspection_id),
            "date_time": _sanitize_csv_text(self.date_time),
            "source": _sanitize_csv_text(self.source),
            "food_item": _sanitize_csv_text(self.food_item),
            "model_class": _sanitize_csv_text(self.model_class),
            "freshness_classification": _sanitize_csv_text(self.freshness_classification),
            "quality_status": _sanitize_csv_text(self.quality_status),
            "confidence_score": (
                f"{self.confidence_score:.4f}" if self.confidence_score is not None else ""
            ),
            "confidence_percent": (
                f"{self.confidence_percent:.2f}" if self.confidence_percent is not None else ""
            ),
            "confidence_level": _sanitize_csv_text(self.confidence_level),
            "inspection_result": _sanitize_csv_text(self.inspection_result),
            "recommended_action": _sanitize_csv_text(self.recommended_action),
            "fresh_probability_percent": (
                f"{self.fresh_probability_percent:.2f}"
                if self.fresh_probability_percent is not None
                else ""
            ),
            "rotten_probability_percent": (
                f"{self.rotten_probability_percent:.2f}"
                if self.rotten_probability_percent is not None
                else ""
            ),
        }


def _sanitize_csv_text(value: str) -> str:
    """Guard against spreadsheet formula injection in text cells."""
    if value and value[0] in ("=", "+", "@", "\t", "\r"):
        return "'" + value
    return value


def _clean_text(value: Any, default: str = "N/A") -> str:
    """Convert a value to a stripped string, falling back when missing."""
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _parse_float(value: Any) -> float | None:
    """Parse an optional finite float without failing on missing values."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num or num in (float("inf"), float("-inf")):
        return None
    return num


def _format_datetime_for_display(raw_timestamp: Any) -> tuple[str, str]:
    """Return ``(display_datetime, compact_date_tag)`` in UTC."""
    if isinstance(raw_timestamp, str) and raw_timestamp.strip():
        text = raw_timestamp.strip()
        iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(iso_candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
            return dt.strftime("%Y-%m-%d %H:%M:%S UTC"), dt.strftime("%Y%m%d")
        except ValueError:
            # Keep user-provided timestamp text cleanly if non-ISO.
            tag = datetime.now(timezone.utc).strftime("%Y%m%d")
            return text, tag

    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d %H:%M:%S UTC"), now.strftime("%Y%m%d")


def _generate_inspection_id(date_tag: str, sequence: int) -> str:
    """Build a readable FreshVision AI inspection identifier."""
    return f"FV-{date_tag}-{sequence:04d}"


def normalize_inspection_record(
    record: InspectionResult | Mapping[str, Any],
    *,
    sequence: int = 1,
) -> NormalizedInspectionRecord:
    """Normalize an ``InspectionResult`` or raw dict into report fields."""
    if isinstance(record, InspectionResult):
        raw: Mapping[str, Any] = record.to_dict()
    elif isinstance(record, Mapping):
        raw = record
    else:
        raise TypeError(
            "Each inspection record must be an InspectionResult or dict, "
            f"got {type(record).__name__}."
        )

    raw_ts = raw.get("inspected_at") or raw.get("date_time") or raw.get("timestamp")
    display_dt, date_tag = _format_datetime_for_display(raw_ts)

    inspection_id = _clean_text(raw.get("inspection_id"), default="")
    if not inspection_id:
        inspection_id = _generate_inspection_id(date_tag, sequence)

    source = _clean_text(raw.get("source"), default="N/A")
    food_item = _clean_text(
        raw.get("produce_type") or raw.get("food_item"),
        default="Unknown",
    )
    model_class = _clean_text(
        raw.get("class_label") or raw.get("model_class"),
        default="N/A",
    )
    freshness = _clean_text(
        raw.get("freshness") or raw.get("freshness_classification"),
        default="Unknown",
    )
    quality_status = _clean_text(raw.get("quality_status"), default="UNKNOWN").upper()

    confidence = _parse_float(raw.get("confidence", raw.get("confidence_score")))
    confidence_pct = _parse_float(raw.get("confidence_percent"))
    if confidence_pct is None and confidence is not None:
        confidence_pct = round(confidence * 100.0, 2)
    if confidence is None and confidence_pct is not None:
        confidence = round(confidence_pct / 100.0, 6)

    confidence_level = _clean_text(raw.get("confidence_level"), default="N/A")
    inspection_result = _clean_text(
        raw.get("status_label") or raw.get("inspection_result"),
        default="N/A",
    )
    recommended_action = _clean_text(
        raw.get("recommended_action"),
        default="No recommendation provided.",
    )

    fresh_prob_pct: float | None = None
    rotten_prob_pct: float | None = None
    breakdown = raw.get("produce_freshness_scores")
    if isinstance(breakdown, Mapping):
        fresh_val = _parse_float(breakdown.get("Fresh"))
        rotten_val = _parse_float(breakdown.get("Rotten"))
        if fresh_val is not None:
            fresh_prob_pct = round(fresh_val * 100.0, 2)
        if rotten_val is not None:
            rotten_prob_pct = round(rotten_val * 100.0, 2)
    else:
        fresh_prob_pct = _parse_float(raw.get("fresh_probability_percent"))
        rotten_prob_pct = _parse_float(raw.get("rotten_probability_percent"))

    raw_top = raw.get("top_predictions")
    top_preds: list[dict[str, Any]] = []
    if isinstance(raw_top, Sequence) and not isinstance(raw_top, (str, bytes)):
        for item in raw_top:
            if isinstance(item, Mapping):
                top_preds.append(dict(item))

    raw_image_path = raw.get("image_path")
    image_path_str = _clean_text(raw_image_path, default="") or None

    return NormalizedInspectionRecord(
        inspection_id=inspection_id,
        date_time=display_dt,
        source=source,
        food_item=food_item,
        model_class=model_class,
        freshness_classification=freshness,
        quality_status=quality_status,
        confidence_score=round(confidence, 6) if confidence is not None else None,
        confidence_percent=round(confidence_pct, 2) if confidence_pct is not None else None,
        confidence_level=confidence_level,
        inspection_result=inspection_result,
        recommended_action=recommended_action,
        fresh_probability_percent=fresh_prob_pct,
        rotten_probability_percent=rotten_prob_pct,
        top_predictions=tuple(top_preds),
        image_path=image_path_str,
    )


def normalize_inspection_records(
    records: InspectionResult | Mapping[str, Any] | Sequence[InspectionResult | Mapping[str, Any]],
    *,
    start_sequence: int = 1,
    allow_empty: bool = False,
) -> list[NormalizedInspectionRecord]:
    """Normalize a single inspection entry or sequence of entries."""
    if isinstance(records, (InspectionResult, Mapping)):
        items: list[InspectionResult | Mapping[str, Any]] = [records]
    elif isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
        items = list(records)
    else:
        raise TypeError(
            "records must be an InspectionResult, dict, or sequence of them; "
            f"got {type(records).__name__}."
        )

    if not items and not allow_empty:
        raise ValueError("Cannot generate a report with zero inspection records.")

    return [
        normalize_inspection_record(item, sequence=start_sequence + offset)
        for offset, item in enumerate(items)
    ]


def load_inspection_records_from_json(json_path: Path | str) -> list[dict[str, Any]]:
    """Load inspection result dictionaries saved by ``FoodQualityInspector``."""
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Inspection JSON file not found: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    except OSError as exc:
        raise ReportGenerationError(f"Could not read JSON file {path}: {exc}") from exc

    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        return [item for item in payload["results"] if isinstance(item, dict)]
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list):
        records = [item for item in payload if isinstance(item, dict)]
        if len(records) != len(payload):
            raise ValueError(f"All items in {path} must be JSON objects.")
        return records
    raise ValueError(f"Unsupported inspection JSON format in {path}.")


# =============================================================================
# Subtask 3.3.1: CSV Inspection Log Generation
# =============================================================================

def _count_existing_csv_rows(csv_path: Path) -> int:
    """Count existing data rows in a CSV log file (excluding header)."""
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)
    return max(0, len(rows) - 1)


def generate_csv_bytes(
    records: InspectionResult | Mapping[str, Any] | Sequence[InspectionResult | Mapping[str, Any]],
    *,
    start_sequence: int = 1,
    allow_empty: bool = False,
) -> bytes:
    """Generate an Excel-compatible UTF-8-with-BOM CSV log as downloadable bytes."""
    normalized = normalize_inspection_records(
        records,
        start_sequence=start_sequence,
        allow_empty=allow_empty,
    )
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=CSV_FIELDNAMES,
        lineterminator="\r\n",
        quoting=csv.QUOTE_MINIMAL,
    )
    writer.writeheader()
    for item in normalized:
        writer.writerow(item.to_csv_row())
    return buffer.getvalue().encode("utf-8-sig")


def generate_csv_log(
    records: InspectionResult | Mapping[str, Any] | Sequence[InspectionResult | Mapping[str, Any]],
    output_path: Path | str = DEFAULT_OUTPUT_DIR / DEFAULT_CSV_FILENAME,
    *,
    append: bool = False,
    allow_empty: bool = False,
) -> Path:
    """Write or append an Excel-compatible CSV inspection log to ``output_path``."""
    path = Path(output_path)
    if path.suffix.lower() != ".csv":
        raise ValueError(f"CSV output path must end with '.csv', got: {path}")

    existing_rows = _count_existing_csv_rows(path) if append else 0
    start_seq = existing_rows + 1
    normalized = normalize_inspection_records(
        records,
        start_sequence=start_seq,
        allow_empty=allow_empty,
    )

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not (append and path.is_file() and path.stat().st_size > 0)
        mode = "a" if append else "w"
        with path.open(mode, encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=CSV_FIELDNAMES,
                lineterminator="\r\n",
                quoting=csv.QUOTE_MINIMAL,
            )
            if write_header:
                writer.writeheader()
            for item in normalized:
                writer.writerow(item.to_csv_row())
    except OSError as exc:
        raise ReportGenerationError(f"Failed to write CSV log to {path}: {exc}") from exc

    return path


# =============================================================================
# Subtask 3.3.2: PDF Inspection Report Generation
# =============================================================================

def _resolve_image_path(source: str) -> Path | None:
    """Resolve a local image path for optional PDF thumbnail embedding."""
    if not source or source == "N/A":
        return None
    candidate = Path(source)
    if candidate.is_file():
        return candidate
    rel_candidate = PROJECT_ROOT / source
    if rel_candidate.is_file():
        return rel_candidate
    return None


def _build_confidence_bar_drawing(percent: float | None, status: str) -> Any:
    """Build a crisp horizontal confidence bar graphic for a PDF detail card."""
    from reportlab.graphics.shapes import Drawing, Rect, String
    from reportlab.lib import colors

    width = 195
    height = 14
    drawing = Drawing(width, height)

    # Track background
    drawing.add(
        Rect(
            0,
            2,
            width,
            10,
            rx=4,
            ry=4,
            fillColor=colors.HexColor("#E5EAE5"),
            strokeColor=None,
        )
    )

    clamped = 0.0 if percent is None else max(0.0, min(100.0, percent))
    fill_width = (clamped / 100.0) * width
    fg_hex, _ = STATUS_COLORS.get(status, DEFAULT_STATUS_COLOR)

    if fill_width > 0:
        drawing.add(
            Rect(
                0,
                2,
                max(fill_width, 4.0),
                10,
                rx=4,
                ry=4,
                fillColor=colors.HexColor(fg_hex),
                strokeColor=None,
            )
        )
    if percent is None:
        drawing.add(
            String(
                width / 2.0,
                4,
                "N/A",
                fontName="Helvetica",
                fontSize=6.5,
                fillColor=colors.HexColor(COLOR_MUTED),
                textAnchor="middle",
            )
        )
    return drawing


def _safe_pdf_text(text: str) -> str:
    """Escape XML special characters for ReportLab Paragraph markup."""
    return xml_escape(str(text))


def _load_thumbnail_flowable(image_path: Path, max_size_pt: float = 92.0) -> Any | None:
    """Load an image thumbnail safely as a ReportLab ``Image`` flowable."""
    try:
        from PIL import Image as PILImage
        from reportlab.platypus import Image as RLImage

        with PILImage.open(image_path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w <= 0 or h <= 0:
                return None
            scale = min(max_size_pt / w, max_size_pt / h)
            img_buffer = io.BytesIO()
            rgb.save(img_buffer, format="JPEG", quality=90)
            img_buffer.seek(0)
            return RLImage(img_buffer, width=w * scale, height=h * scale)
    except Exception:
        return None


def _build_pdf_document(
    buffer: io.BytesIO,
    normalized: Sequence[NormalizedInspectionRecord],
    *,
    report_title: str = "Food Quality Inspection Report",
    include_images: bool = False,
) -> bytes:
    """Render the complete FreshVision AI PDF inspection report into bytes."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.pdfgen import canvas as pdf_canvas
        from reportlab.platypus import (
            KeepTogether,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:
        raise ReportGenerationError(
            "ReportLab is required for PDF generation. Install it with: pip install reportlab"
        ) from exc

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    class NumberedCanvas(pdf_canvas.Canvas):
        """Canvas adding consistent header accent and 'Page X of Y' footer."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._saved_page_states: list[dict[str, Any]] = []

        def showPage(self) -> None:
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self) -> None:
            total_pages = len(self._saved_page_states)
            for state in self._saved_page_states:
                self.__dict__.update(state)
                self._draw_footer(total_pages)
                super().showPage()
            super().save()

        def _draw_footer(self, total_pages: int) -> None:
            page_w, _ = A4
            self.saveState()
            self.setStrokeColor(colors.HexColor(COLOR_BORDER))
            self.setLineWidth(0.6)
            self.line(18 * mm, 14 * mm, page_w - 18 * mm, 14 * mm)
            self.setFont("Helvetica", 7.5)
            self.setFillColor(colors.HexColor(COLOR_MUTED))
            self.drawString(18 * mm, 9.5 * mm, f"{PROJECT_NAME} — {report_title}")
            self.drawCentredString(page_w / 2.0, 9.5 * mm, f"Generated: {generated_at}")
            self.drawRightString(
                page_w - 18 * mm,
                9.5 * mm,
                f"Page {self._pageNumber} of {total_pages}",
            )
            self.restoreState()

    page_w, _ = A4
    margin = 16 * mm
    content_w = page_w - 2 * margin

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=14 * mm,
        bottomMargin=19 * mm,
        title=f"{PROJECT_NAME} - {report_title}",
        author=PROJECT_NAME,
        subject="Food Freshness Detection and Quality Inspection Report",
    )

    styles = getSampleStyleSheet()
    s_brand = ParagraphStyle(
        "FVBrand",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=23,
        textColor=colors.white,
        spaceAfter=2,
        alignment=0,
    )
    s_brand_sub = ParagraphStyle(
        "FVBrandSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#E8F5E9"),
    )
    s_meta_right = ParagraphStyle(
        "FVMetaRight",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11.5,
        textColor=colors.HexColor("#E8F5E9"),
        alignment=2,
    )
    s_section = ParagraphStyle(
        "FVSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=colors.HexColor(COLOR_PRIMARY),
        spaceBefore=8,
        spaceAfter=5,
    )
    s_body = ParagraphStyle(
        "FVBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor(COLOR_TEXT),
    )
    s_label = ParagraphStyle(
        "FVLabel",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10.5,
        textColor=colors.HexColor(COLOR_MUTED),
    )
    s_small = ParagraphStyle(
        "FVSmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor(COLOR_TEXT),
    )
    s_th = ParagraphStyle(
        "FVTH",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.8,
        leading=10,
        textColor=colors.white,
    )

    story: list[Any] = []

    # 1. Branded Header Banner
    report_ref = (
        normalized[0].inspection_id
        if len(normalized) == 1
        else f"BATCH-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    )
    banner_data = [
        [
            [
                Paragraph(_safe_pdf_text(PROJECT_NAME), s_brand),
                Paragraph(_safe_pdf_text(PROJECT_SUBTITLE), s_brand_sub),
            ],
            Paragraph(
                f"<b>{_safe_pdf_text(report_title)}</b><br/>"
                f"Report Ref: {_safe_pdf_text(report_ref)}<br/>"
                f"Generated: {_safe_pdf_text(generated_at)}",
                s_meta_right,
            ),
        ]
    ]
    banner = Table(banner_data, colWidths=[content_w * 0.62, content_w * 0.38])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(COLOR_PRIMARY)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, -1), 12),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
                ("LINEBELOW", (0, 0), (-1, -1), 3, colors.HexColor(COLOR_ACCENT)),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))

    # 2. Executive KPI Summary Strip
    status_counts = {"PASS": 0, "REVIEW": 0, "REJECT": 0, "UNCERTAIN": 0}
    for rec in normalized:
        if rec.quality_status in status_counts:
            status_counts[rec.quality_status] += 1

    kpi_items = [
        ("TOTAL INSPECTED", str(len(normalized)), COLOR_PRIMARY, COLOR_LIGHT_BG),
        ("PASS", str(status_counts["PASS"]), *STATUS_COLORS["PASS"]),
        ("REVIEW", str(status_counts["REVIEW"]), *STATUS_COLORS["REVIEW"]),
        ("REJECT", str(status_counts["REJECT"]), *STATUS_COLORS["REJECT"]),
        ("UNCERTAIN", str(status_counts["UNCERTAIN"]), *STATUS_COLORS["UNCERTAIN"]),
    ]
    kpi_row = [
        Paragraph(
            f"<font size='7' color='{COLOR_MUTED}'><b>{label}</b></font><br/>"
            f"<font size='15' color='{fg}'><b>{val}</b></font>",
            ParagraphStyle(
                f"Kpi_{label}",
                alignment=1,
                leading=17,
                fontName="Helvetica-Bold",
            ),
        )
        for label, val, fg, _ in kpi_items
    ]
    kpi_table = Table([kpi_row], colWidths=[content_w / 5.0] * 5)
    kpi_style_cmds: list[tuple[Any, ...]] = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor(COLOR_BORDER)),
        ("INNERGRID", (0, 0), (-1, -1), 0.7, colors.HexColor(COLOR_BORDER)),
    ]
    for col_idx, (_, _, _, bg) in enumerate(kpi_items):
        kpi_style_cmds.append(("BACKGROUND", (col_idx, 0), (col_idx, 0), colors.HexColor(bg)))
    kpi_table.setStyle(TableStyle(kpi_style_cmds))
    story.append(kpi_table)
    story.append(Spacer(1, 10))

    # 3. Overview Summary Table
    story.append(Paragraph("Inspection Summary", s_section))
    summary_header = [
        Paragraph("Inspection ID", s_th),
        Paragraph("Date &amp; Time", s_th),
        Paragraph("Food Item", s_th),
        Paragraph("Freshness", s_th),
        Paragraph("Confidence", s_th),
        Paragraph("Status", s_th),
    ]
    summary_rows: list[list[Any]] = [summary_header]
    for rec in normalized:
        fg_hex, _ = STATUS_COLORS.get(rec.quality_status, DEFAULT_STATUS_COLOR)
        conf_txt = (
            f"{rec.confidence_percent:.2f}%"
            if rec.confidence_percent is not None
            else "N/A"
        )
        summary_rows.append(
            [
                Paragraph(_safe_pdf_text(rec.inspection_id), s_small),
                Paragraph(_safe_pdf_text(rec.date_time), s_small),
                Paragraph(_safe_pdf_text(rec.food_item), s_small),
                Paragraph(_safe_pdf_text(rec.freshness_classification), s_small),
                Paragraph(_safe_pdf_text(conf_txt), s_small),
                Paragraph(
                    f"<font color='{fg_hex}'><b>{_safe_pdf_text(rec.quality_status)}</b></font>",
                    s_small,
                ),
            ]
        )

    summary_table = Table(
        summary_rows,
        colWidths=[
            content_w * 0.21,
            content_w * 0.24,
            content_w * 0.16,
            content_w * 0.13,
            content_w * 0.13,
            content_w * 0.13,
        ],
        repeatRows=1,
    )
    summary_style_cmds: list[tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(COLOR_SECONDARY)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor(COLOR_BORDER)),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(COLOR_BORDER)),
    ]
    for row_idx in range(1, len(summary_rows)):
        bg = "#FFFFFF" if row_idx % 2 == 1 else COLOR_LIGHT_BG
        summary_style_cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), colors.HexColor(bg)))
    summary_table.setStyle(TableStyle(summary_style_cmds))
    story.append(summary_table)
    story.append(Spacer(1, 10))

    # 4. Detailed Inspection Cards
    story.append(Paragraph("Detailed Inspection Records", s_section))
    for rec in normalized:
        fg_hex, bg_hex = STATUS_COLORS.get(rec.quality_status, DEFAULT_STATUS_COLOR)
        conf_display = (
            f"{rec.confidence_percent:.2f}% ({rec.confidence_score:.4f}) — {rec.confidence_level}"
            if rec.confidence_percent is not None and rec.confidence_score is not None
            else (
                f"{rec.confidence_percent:.2f}% — {rec.confidence_level}"
                if rec.confidence_percent is not None
                else "N/A"
            )
        )
        breakdown_display = "N/A"
        if rec.fresh_probability_percent is not None or rec.rotten_probability_percent is not None:
            fresh_str = (
                f"{rec.fresh_probability_percent:.2f}%"
                if rec.fresh_probability_percent is not None
                else "N/A"
            )
            rotten_str = (
                f"{rec.rotten_probability_percent:.2f}%"
                if rec.rotten_probability_percent is not None
                else "N/A"
            )
            breakdown_display = f"Fresh: {fresh_str}  |  Rotten: {rotten_str}"

        card_header = Table(
            [
                [
                    Paragraph(
                        f"<font color='{COLOR_PRIMARY}'><b>{_safe_pdf_text(rec.food_item)}</b></font> "
                        f"<font color='{COLOR_MUTED}' size='8'>({_safe_pdf_text(rec.inspection_id)})</font>",
                        ParagraphStyle(
                            f"CardTitle_{rec.inspection_id}",
                            fontName="Helvetica-Bold",
                            fontSize=10.5,
                            leading=13,
                        ),
                    ),
                    Paragraph(
                        f"<font color='{fg_hex}'><b>{_safe_pdf_text(rec.quality_status)}</b></font>",
                        ParagraphStyle(
                            f"CardBadge_{rec.inspection_id}",
                            fontName="Helvetica-Bold",
                            fontSize=9,
                            leading=11,
                            alignment=1,
                        ),
                    ),
                ]
            ],
            colWidths=[content_w * 0.78, content_w * 0.22],
        )
        card_header.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, 0), colors.HexColor(COLOR_LIGHT_BG)),
                    ("BACKGROUND", (1, 0), (1, 0), colors.HexColor(bg_hex)),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LINEBELOW", (0, 0), (-1, -1), 0.7, colors.HexColor(COLOR_BORDER)),
                ]
            )
        )

        details_rows: list[list[Any]] = [
            [
                Paragraph("Date &amp; Time", s_label),
                Paragraph(_safe_pdf_text(rec.date_time), s_body),
            ],
            [
                Paragraph("Source Image", s_label),
                Paragraph(_safe_pdf_text(rec.source), s_body),
            ],
            [
                Paragraph("Food Item", s_label),
                Paragraph(_safe_pdf_text(rec.food_item), s_body),
            ],
            [
                Paragraph("Freshness", s_label),
                Paragraph(_safe_pdf_text(rec.freshness_classification), s_body),
            ],
            [
                Paragraph("Model Class", s_label),
                Paragraph(_safe_pdf_text(rec.model_class), s_body),
            ],
            [
                Paragraph("Confidence Score", s_label),
                Paragraph(_safe_pdf_text(conf_display), s_body),
            ],
            [
                Paragraph("Confidence Bar", s_label),
                _build_confidence_bar_drawing(rec.confidence_percent, rec.quality_status),
            ],
            [
                Paragraph("Inspection Result", s_label),
                Paragraph(
                    f"<font color='{fg_hex}'><b>{_safe_pdf_text(rec.inspection_result)}</b></font>",
                    s_body,
                ),
            ],
            [
                Paragraph("Fresh / Rotten Split", s_label),
                Paragraph(_safe_pdf_text(breakdown_display), s_body),
            ],
            [
                Paragraph("Recommended Action", s_label),
                Paragraph(_safe_pdf_text(rec.recommended_action), s_body),
            ],
        ]

        thumb_flowable = None
        if include_images:
            resolved = (
                _resolve_image_path(rec.image_path) if rec.image_path else None
            ) or _resolve_image_path(rec.source)
            if resolved is not None:
                thumb_flowable = _load_thumbnail_flowable(resolved, max_size_pt=96.0)

        if thumb_flowable is not None:
            meta_w = content_w - 110
            details_table = Table(details_rows, colWidths=[meta_w * 0.30, meta_w * 0.70])
            details_table.setStyle(
                TableStyle(
                    [
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            body_section = Table(
                [
                    [
                        details_table,
                        [
                            thumb_flowable,
                            Spacer(1, 3),
                            Paragraph(
                                "<font size='6.5' color='#5F6C7B'>Inspected Image</font>",
                                ParagraphStyle("ImgCap", alignment=1, leading=8),
                            ),
                        ],
                    ]
                ],
                colWidths=[meta_w, 110],
            )
            body_section.setStyle(
                TableStyle(
                    [
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("ALIGN", (1, 0), (1, 0), "CENTER"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 4),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
        else:
            body_section = Table(
                details_rows,
                colWidths=[content_w * 0.25, content_w * 0.75],
            )
            body_section.setStyle(
                TableStyle(
                    [
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
                    ]
                )
            )

        card_elements: list[Any] = [card_header, body_section]

        if rec.top_predictions:
            pred_rows: list[list[Any]] = [
                [
                    Paragraph("Rank", s_label),
                    Paragraph("Model Class", s_label),
                    Paragraph("Food Item", s_label),
                    Paragraph("Freshness", s_label),
                    Paragraph("Confidence", s_label),
                ]
            ]
            for rank, pred in enumerate(rec.top_predictions[:3], start=1):
                p_pct = _parse_float(pred.get("confidence_percent"))
                p_conf = _parse_float(pred.get("confidence"))
                if p_pct is None and p_conf is not None:
                    p_pct = round(p_conf * 100.0, 2)
                pred_rows.append(
                    [
                        Paragraph(str(rank), s_small),
                        Paragraph(_safe_pdf_text(_clean_text(pred.get("class_label"))), s_small),
                        Paragraph(_safe_pdf_text(_clean_text(pred.get("produce_type"))), s_small),
                        Paragraph(_safe_pdf_text(_clean_text(pred.get("freshness"))), s_small),
                        Paragraph(f"{p_pct:.2f}%" if p_pct is not None else "N/A", s_small),
                    ]
                )
            pred_table = Table(
                pred_rows,
                colWidths=[
                    content_w * 0.10,
                    content_w * 0.34,
                    content_w * 0.22,
                    content_w * 0.17,
                    content_w * 0.17,
                ],
            )
            pred_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDF3ED")),
                        ("LINEABOVE", (0, 0), (-1, 0), 0.5, colors.HexColor(COLOR_BORDER)),
                        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#E0E7E0")),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                    ]
                )
            )
            card_elements.append(pred_table)

        card_wrapper = Table([[elem] for elem in card_elements], colWidths=[content_w])
        card_wrapper.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(COLOR_CARD_BG)),
                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor(COLOR_BORDER)),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ]
            )
        )
        story.append(KeepTogether([card_wrapper, Spacer(1, 10)]))

    doc.build(story, canvasmaker=NumberedCanvas)
    return buffer.getvalue()


def generate_pdf_bytes(
    records: InspectionResult | Mapping[str, Any] | Sequence[InspectionResult | Mapping[str, Any]],
    *,
    report_title: str = "Food Quality Inspection Report",
    include_images: bool = False,
    start_sequence: int = 1,
) -> bytes:
    """Generate a downloadable PDF inspection report as raw bytes."""
    normalized = normalize_inspection_records(records, start_sequence=start_sequence)
    buffer = io.BytesIO()
    return _build_pdf_document(
        buffer,
        normalized,
        report_title=report_title,
        include_images=include_images,
    )


def generate_pdf_report(
    records: InspectionResult | Mapping[str, Any] | Sequence[InspectionResult | Mapping[str, Any]],
    output_path: Path | str = DEFAULT_OUTPUT_DIR / DEFAULT_PDF_FILENAME,
    *,
    report_title: str = "Food Quality Inspection Report",
    include_images: bool = False,
    start_sequence: int = 1,
) -> Path:
    """Write a downloadable PDF inspection report to ``output_path``."""
    path = Path(output_path)
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"PDF output path must end with '.pdf', got: {path}")

    pdf_bytes = generate_pdf_bytes(
        records,
        report_title=report_title,
        include_images=include_images,
        start_sequence=start_sequence,
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pdf_bytes)
    except OSError as exc:
        raise ReportGenerationError(f"Failed to write PDF report to {path}: {exc}") from exc

    return path


def export_inspection_reports(
    records: InspectionResult | Mapping[str, Any] | Sequence[InspectionResult | Mapping[str, Any]],
    *,
    csv_path: Path | str | None = None,
    pdf_path: Path | str | None = None,
    append_csv: bool = False,
    report_title: str = "Food Quality Inspection Report",
    include_images: bool = False,
) -> dict[str, Path]:
    """Generate both CSV and PDF reports from the same inspection results."""
    generated: dict[str, Path] = {}
    if csv_path is not None:
        generated["csv"] = generate_csv_log(records, csv_path, append=append_csv)
    if pdf_path is not None:
        generated["pdf"] = generate_pdf_report(
            records,
            pdf_path,
            report_title=report_title,
            include_images=include_images,
        )
    if not generated:
        raise ValueError("Provide at least one of csv_path or pdf_path.")
    return generated


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FreshVision AI - CSV and PDF Inspection Report Generator (Task 3.3)"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input",
        type=Path,
        help="Path to an inspection results JSON file (from FoodQualityInspector).",
    )
    source.add_argument(
        "--demo",
        action="store_true",
        help="Generate sample CSV and/or PDF reports using the built-in Task 3.2 demo workflow.",
    )

    parser.add_argument(
        "--format",
        choices=("csv", "pdf", "both"),
        default="both",
        help="Which report format(s) to generate (default: both).",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / DEFAULT_CSV_FILENAME,
        help=f"Output path for CSV log (default: {DEFAULT_OUTPUT_DIR / DEFAULT_CSV_FILENAME}).",
    )
    parser.add_argument(
        "--pdf-output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / DEFAULT_PDF_FILENAME,
        help=f"Output path for PDF report (default: {DEFAULT_OUTPUT_DIR / DEFAULT_PDF_FILENAME}).",
    )
    parser.add_argument(
        "--append-csv",
        action="store_true",
        help="Append rows to an existing CSV log instead of overwriting it.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Food Quality Inspection Report",
        help="Report title displayed in the PDF header and footer.",
    )
    parser.add_argument(
        "--include-images",
        action="store_true",
        help="Embed source image thumbnails in the PDF when image files exist locally.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.demo:
            inspector = FoodQualityInspector()
            preds, sources = _build_demo_predictions(inspector.class_names)
            records: list[Any] = inspector.inspect_batch(preds, sources=sources)
        else:
            records = load_inspection_records_from_json(args.input)

        csv_target = args.csv_output if args.format in ("csv", "both") else None
        pdf_target = args.pdf_output if args.format in ("pdf", "both") else None
        outputs = export_inspection_reports(
            records,
            csv_path=csv_target,
            pdf_path=pdf_target,
            append_csv=args.append_csv,
            report_title=args.title,
            include_images=args.include_images,
        )
    except (FileNotFoundError, ValueError, TypeError, ReportGenerationError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for kind, out_path in outputs.items():
        print(f"Generated {kind.upper()} report: {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
