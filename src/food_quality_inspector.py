"""Food quality inspection logic for FreshVision AI (Task 3.2).

Converts raw classification model outputs (20-class EfficientNet-B0 softmax
probabilities or logits aligned with ``models/class_names.json``) into
structured food quality inspection results:

- Subtask 3.2.1: Extract produce type and freshness classification.
- Subtask 3.2.2: Generate confidence score and quality status.

This module is self-contained and has no runtime dependency on TensorFlow so
it can be imported by training/evaluation scripts, inference pipelines, APIs,
and automated tests alike.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "freshvision_efficientnet_finetuned.keras"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

DEFAULT_HIGH_CONFIDENCE_THRESHOLD = 0.80
DEFAULT_MEDIUM_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_TOP_K = 3
PROBABILITY_SUM_TOLERANCE = 0.02

# Friendly display names for compact dataset class tokens.
PRODUCE_DISPLAY_NAMES: dict[str, str] = {
    "bellpepper": "Bell Pepper",
}

VALID_FRESHNESS_LABELS: dict[str, str] = {
    "fresh": "Fresh",
    "rotten": "Rotten",
}


class QualityStatus(str, Enum):
    """Standardized quality inspection outcomes."""

    PASS = "PASS"
    REVIEW = "REVIEW"
    REJECT = "REJECT"
    UNCERTAIN = "UNCERTAIN"


class ConfidenceLevel(str, Enum):
    """Qualitative confidence bands derived from prediction probability."""

    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


@dataclass(frozen=True)
class ClassificationResult:
    """Output of Subtask 3.2.1: extracted produce type and freshness."""

    class_index: int | None
    class_label: str
    produce_type: str
    freshness: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_index": self.class_index,
            "class_label": self.class_label,
            "produce_type": self.produce_type,
            "freshness": self.freshness,
        }


@dataclass(frozen=True)
class TopPrediction:
    """Ranked candidate class from a model probability vector."""

    class_index: int
    class_label: str
    produce_type: str
    freshness: str
    confidence: float
    confidence_percent: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_index": self.class_index,
            "class_label": self.class_label,
            "produce_type": self.produce_type,
            "freshness": self.freshness,
            "confidence": self.confidence,
            "confidence_percent": self.confidence_percent,
        }


@dataclass(frozen=True)
class InspectionResult:
    """Complete Task 3.2 food quality inspection result."""

    class_index: int | None
    class_label: str
    produce_type: str
    freshness: str
    confidence: float
    confidence_percent: float
    confidence_level: str
    quality_status: str
    status_label: str
    recommended_action: str
    top_predictions: tuple[TopPrediction, ...] = ()
    produce_freshness_scores: dict[str, float] | None = None
    source: str | None = None
    inspected_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize the inspection result to a JSON-compatible dictionary."""
        return {
            "source": self.source,
            "class_index": self.class_index,
            "class_label": self.class_label,
            "produce_type": self.produce_type,
            "freshness": self.freshness,
            "confidence": self.confidence,
            "confidence_percent": self.confidence_percent,
            "confidence_level": self.confidence_level,
            "quality_status": self.quality_status,
            "status_label": self.status_label,
            "recommended_action": self.recommended_action,
            "produce_freshness_scores": self.produce_freshness_scores,
            "top_predictions": [item.to_dict() for item in self.top_predictions],
            "inspected_at": self.inspected_at,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize the inspection result to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def format_report(self) -> str:
        """Format the inspection result as a clear human-readable report."""
        width = 58
        border = "=" * width
        divider = "-" * width
        lines = [
            border,
            "FRESHVISION AI - FOOD QUALITY INSPECTION REPORT",
            border,
        ]
        if self.source:
            lines.append(f"Source            : {self.source}")
        lines.extend(
            [
                f"Produce Type      : {self.produce_type}",
                f"Freshness         : {self.freshness}",
                f"Model Class       : {self.class_label}",
                f"Confidence Score  : {self.confidence_percent:.2f}% ({self.confidence:.4f}) [{self.confidence_level}]",
                divider,
                f"Quality Status    : [{self.quality_status}] {self.status_label}",
                f"Recommended Action: {self.recommended_action}",
            ]
        )
        if self.produce_freshness_scores:
            fresh_pct = self.produce_freshness_scores.get("Fresh", 0.0) * 100.0
            rotten_pct = self.produce_freshness_scores.get("Rotten", 0.0) * 100.0
            other_pct = max(0.0, 100.0 - fresh_pct - rotten_pct)
            breakdown = f"Fresh {fresh_pct:.2f}% | Rotten {rotten_pct:.2f}%"
            if other_pct >= 0.01:
                breakdown += f" | Other produce {other_pct:.2f}%"
            lines.append(f"Produce Breakdown : {breakdown}")
        if self.top_predictions:
            lines.append(divider)
            lines.append(f"Top {len(self.top_predictions)} Predictions:")
            for rank, item in enumerate(self.top_predictions, start=1):
                lines.append(
                    f"  {rank}. {item.class_label:<20} "
                    f"({item.produce_type}, {item.freshness}) - {item.confidence_percent:6.2f}%"
                )
        lines.append(border)
        return "\n".join(lines)


def _format_produce_name(raw_name: str) -> str:
    """Normalize a raw produce token into a readable display name."""
    cleaned = " ".join(raw_name.replace("-", "_").split("_")).strip()
    if not cleaned:
        raise ValueError("Produce type cannot be empty.")
    compact = cleaned.replace(" ", "").lower()
    if compact in PRODUCE_DISPLAY_NAMES:
        return PRODUCE_DISPLAY_NAMES[compact]
    return " ".join(word.capitalize() for word in cleaned.split())


def load_class_names(class_names_path: Path | str = DEFAULT_CLASS_NAMES_PATH) -> list[str]:
    """Load and validate the ordered class list from ``models/class_names.json``."""
    path = Path(class_names_path)
    if not path.is_file():
        raise FileNotFoundError(f"Class names file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Class names file must contain a non-empty JSON list: {path}")

    class_names: list[str] = []
    seen: set[str] = set()
    for idx, entry in enumerate(data):
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(f"Invalid class name at index {idx} in {path}: {entry!r}")
        label = entry.strip()
        if label in seen:
            raise ValueError(f"Duplicate class name {label!r} in {path}")
        seen.add(label)
        class_names.append(label)
    return class_names


def parse_class_label(class_label: str) -> tuple[str, str]:
    """Extract ``(produce_type, freshness)`` from a predicted class label.

    Supports both the model output naming convention (``Fresh_Apple``,
    ``Rotten_Bellpepper``) and dataset folder convention (``Apple___Fresh``).
    """
    if not isinstance(class_label, str) or not class_label.strip():
        raise ValueError(f"Class label must be a non-empty string, got {class_label!r}.")

    label = class_label.strip()

    # Dataset folder convention: "<Produce>___<Freshness>"
    if "___" in label:
        parts = [part.strip() for part in label.split("___") if part.strip()]
        if len(parts) != 2:
            raise ValueError(f"Malformed class label {class_label!r}.")
        left, right = parts
        if right.lower() in VALID_FRESHNESS_LABELS:
            return _format_produce_name(left), VALID_FRESHNESS_LABELS[right.lower()]
        if left.lower() in VALID_FRESHNESS_LABELS:
            return _format_produce_name(right), VALID_FRESHNESS_LABELS[left.lower()]
        raise ValueError(
            f"Unsupported freshness label in {class_label!r}. Expected 'Fresh' or 'Rotten'."
        )

    # Model class convention: "<Freshness>_<Produce>" (e.g. "Fresh_Apple")
    if "_" in label:
        first, rest = label.split("_", 1)
        if first.lower() in VALID_FRESHNESS_LABELS and rest.strip():
            if rest.strip().lower() in VALID_FRESHNESS_LABELS:
                raise ValueError(
                    f"Missing produce type in class label {class_label!r}."
                )
            return _format_produce_name(rest), VALID_FRESHNESS_LABELS[first.lower()]
        prefix, last = label.rsplit("_", 1)
        if last.lower() in VALID_FRESHNESS_LABELS and prefix.strip():
            if prefix.strip().lower() in VALID_FRESHNESS_LABELS:
                raise ValueError(
                    f"Missing produce type in class label {class_label!r}."
                )
            return _format_produce_name(prefix), VALID_FRESHNESS_LABELS[last.lower()]

    raise ValueError(
        f"Could not parse produce type and freshness from class label {class_label!r}. "
        "Expected format like 'Fresh_Apple' or 'Rotten_Tomato'."
    )


def _softmax(values: np.ndarray) -> np.ndarray:
    """Compute a numerically stable softmax over a 1D array of logits."""
    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values)


def _normalize_prediction_vector(
    prediction: Sequence[float] | np.ndarray,
    expected_length: int,
    *,
    from_logits: bool = False,
) -> np.ndarray:
    """Validate and normalize a single model output vector to shape ``(C,)``."""
    raw_arr = np.asarray(prediction)
    if raw_arr.dtype == np.bool_:
        raise ValueError("Prediction vector must contain numeric values, not booleans.")
    arr = raw_arr.astype(np.float64, copy=False)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 1:
        raise ValueError(
            f"Expected a 1D prediction vector of length {expected_length} "
            f"(or shape (1, {expected_length})), got shape {arr.shape}."
        )
    if arr.shape[0] != expected_length:
        raise ValueError(
            f"Prediction length ({arr.shape[0]}) does not match "
            f"number of classes ({expected_length})."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Prediction vector contains NaN or infinite values.")

    if from_logits:
        return _softmax(arr)

    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(
            "Probability values must be between 0.0 and 1.0. "
            "Pass from_logits=True if supplying raw logits."
        )

    prob_sum = float(np.sum(arr))
    if not (1.0 - PROBABILITY_SUM_TOLERANCE <= prob_sum <= 1.0 + PROBABILITY_SUM_TOLERANCE):
        raise ValueError(
            f"Probability vector must sum to approximately 1.0, got {prob_sum:.4f}. "
            "Pass from_logits=True if supplying raw logits."
        )
    # Preserve exact boundary values (e.g., 0.80, 0.60) when already normalized.
    if abs(prob_sum - 1.0) <= 1e-9:
        return arr
    return arr / prob_sum


def _validate_confidence(confidence: float) -> float:
    """Validate a scalar confidence score in ``[0.0, 1.0]``."""
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float, np.floating, np.integer)):
        raise ValueError(f"Confidence must be a numeric value, got {confidence!r}.")
    value = float(confidence)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"Confidence must be a finite number in [0.0, 1.0], got {value}.")
    return value


def _validate_thresholds(high_threshold: float, medium_threshold: float) -> tuple[float, float]:
    high = float(high_threshold)
    medium = float(medium_threshold)
    if not (0.0 < medium < high <= 1.0):
        raise ValueError(
            "Thresholds must satisfy 0.0 < medium_threshold < high_threshold <= 1.0; "
            f"got medium={medium}, high={high}."
        )
    return high, medium


def classify_confidence(
    confidence: float,
    *,
    high_threshold: float = DEFAULT_HIGH_CONFIDENCE_THRESHOLD,
    medium_threshold: float = DEFAULT_MEDIUM_CONFIDENCE_THRESHOLD,
) -> str:
    """Map a probability confidence score to ``High``, ``Medium``, or ``Low``."""
    score = _validate_confidence(confidence)
    high, medium = _validate_thresholds(high_threshold, medium_threshold)
    if score >= high:
        return ConfidenceLevel.HIGH.value
    if score >= medium:
        return ConfidenceLevel.MEDIUM.value
    return ConfidenceLevel.LOW.value


def determine_quality_status(
    freshness: str,
    confidence: float,
    *,
    high_threshold: float = DEFAULT_HIGH_CONFIDENCE_THRESHOLD,
    medium_threshold: float = DEFAULT_MEDIUM_CONFIDENCE_THRESHOLD,
) -> tuple[str, str, str]:
    """Determine ``(quality_status, status_label, recommended_action)``.

    Decision matrix:
    - Low confidence (< medium_threshold): ``UNCERTAIN``
    - Fresh + High confidence (>= high_threshold): ``PASS``
    - Fresh + Medium confidence: ``REVIEW``
    - Rotten + High confidence (>= high_threshold): ``REJECT``
    - Rotten + Medium confidence: ``REVIEW``
    """
    if not isinstance(freshness, str) or freshness.strip().lower() not in VALID_FRESHNESS_LABELS:
        raise ValueError(f"Freshness must be 'Fresh' or 'Rotten', got {freshness!r}.")
    canonical_freshness = VALID_FRESHNESS_LABELS[freshness.strip().lower()]
    level = classify_confidence(
        confidence,
        high_threshold=high_threshold,
        medium_threshold=medium_threshold,
    )

    if level == ConfidenceLevel.LOW.value:
        return (
            QualityStatus.UNCERTAIN.value,
            "Uncertain - Manual Inspection Required",
            "Model confidence is low. Re-scan with clearer lighting or inspect manually.",
        )

    if canonical_freshness == "Fresh":
        if level == ConfidenceLevel.HIGH.value:
            return (
                QualityStatus.PASS.value,
                "Fresh - Good Quality",
                "Approved for consumption, storage, or sale.",
            )
        return (
            QualityStatus.REVIEW.value,
            "Likely Fresh - Verify Quality",
            "Appears fresh with moderate confidence. Perform a quick visual check.",
        )

    # canonical_freshness == "Rotten"
    if level == ConfidenceLevel.HIGH.value:
        return (
            QualityStatus.REJECT.value,
            "Rotten - Poor Quality",
            "Not suitable for consumption or sale. Remove and discard spoiled produce.",
        )
    return (
        QualityStatus.REVIEW.value,
        "Likely Rotten - Inspect Closely",
        "Shows signs of spoilage with moderate confidence. Inspect manually before deciding.",
    )


def extract_classification(
    prediction: Sequence[float] | np.ndarray,
    class_names: Sequence[str],
    *,
    from_logits: bool = False,
) -> tuple[ClassificationResult, np.ndarray]:
    """Extract produce type and freshness from a model prediction vector."""
    if not class_names:
        raise ValueError("class_names must be a non-empty sequence.")
    probs = _normalize_prediction_vector(
        prediction,
        expected_length=len(class_names),
        from_logits=from_logits,
    )
    pred_idx = int(np.argmax(probs))
    class_label = class_names[pred_idx]
    produce_type, freshness = parse_class_label(class_label)
    classification = ClassificationResult(
        class_index=pred_idx,
        class_label=class_label,
        produce_type=produce_type,
        freshness=freshness,
    )
    return classification, probs


class FoodQualityInspector:
    """High-level inspector integrating Task 3.2 subtasks with FreshVision AI."""

    def __init__(
        self,
        class_names: Sequence[str] | None = None,
        *,
        class_names_path: Path | str = DEFAULT_CLASS_NAMES_PATH,
        high_confidence_threshold: float = DEFAULT_HIGH_CONFIDENCE_THRESHOLD,
        medium_confidence_threshold: float = DEFAULT_MEDIUM_CONFIDENCE_THRESHOLD,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self.high_confidence_threshold, self.medium_confidence_threshold = _validate_thresholds(
            high_confidence_threshold,
            medium_confidence_threshold,
        )
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}.")

        if class_names is None:
            loaded = load_class_names(class_names_path)
        else:
            loaded = [str(name).strip() for name in class_names]
            if not loaded or any(not name for name in loaded):
                raise ValueError("class_names must contain non-empty strings.")
            if len(set(loaded)) != len(loaded):
                raise ValueError("class_names must not contain duplicates.")

        self.class_names: list[str] = loaded
        self.top_k = min(top_k, len(self.class_names))
        self._parsed_classes: list[tuple[str, str]] = [
            parse_class_label(label) for label in self.class_names
        ]

    def extract_produce_and_freshness(
        self,
        prediction: Sequence[float] | np.ndarray,
        *,
        from_logits: bool = False,
    ) -> ClassificationResult:
        """Subtask 3.2.1: Identify produce type and freshness from a prediction."""
        classification, _ = extract_classification(
            prediction,
            self.class_names,
            from_logits=from_logits,
        )
        return classification

    def _compute_produce_freshness_scores(
        self,
        probs: np.ndarray,
        produce_type: str,
    ) -> dict[str, float]:
        """Aggregate Fresh vs Rotten probabilities for the identified produce."""
        fresh_total = 0.0
        rotten_total = 0.0
        for idx, (candidate_produce, candidate_freshness) in enumerate(self._parsed_classes):
            if candidate_produce == produce_type:
                if candidate_freshness == "Fresh":
                    fresh_total += float(probs[idx])
                else:
                    rotten_total += float(probs[idx])
        return {
            "Fresh": round(fresh_total, 6),
            "Rotten": round(rotten_total, 6),
        }

    def _build_top_predictions(self, probs: np.ndarray) -> tuple[TopPrediction, ...]:
        """Return the top-k ranked predictions with parsed metadata."""
        sorted_indices = np.argsort(probs)[::-1][: self.top_k]
        top_items: list[TopPrediction] = []
        for idx in sorted_indices:
            i = int(idx)
            conf = float(probs[i])
            produce_type, freshness = self._parsed_classes[i]
            top_items.append(
                TopPrediction(
                    class_index=i,
                    class_label=self.class_names[i],
                    produce_type=produce_type,
                    freshness=freshness,
                    confidence=round(conf, 6),
                    confidence_percent=round(conf * 100.0, 2),
                )
            )
        return tuple(top_items)

    def inspect_prediction(
        self,
        prediction: Sequence[float] | np.ndarray,
        *,
        source: str | None = None,
        from_logits: bool = False,
    ) -> InspectionResult:
        """Inspect a single model probability/logit vector."""
        classification, probs = extract_classification(
            prediction,
            self.class_names,
            from_logits=from_logits,
        )
        assert classification.class_index is not None
        confidence = float(probs[classification.class_index])
        confidence_level = classify_confidence(
            confidence,
            high_threshold=self.high_confidence_threshold,
            medium_threshold=self.medium_confidence_threshold,
        )
        quality_status, status_label, recommended_action = determine_quality_status(
            classification.freshness,
            confidence,
            high_threshold=self.high_confidence_threshold,
            medium_threshold=self.medium_confidence_threshold,
        )
        freshness_scores = self._compute_produce_freshness_scores(
            probs,
            classification.produce_type,
        )
        top_predictions = self._build_top_predictions(probs)
        return InspectionResult(
            class_index=classification.class_index,
            class_label=classification.class_label,
            produce_type=classification.produce_type,
            freshness=classification.freshness,
            confidence=round(confidence, 6),
            confidence_percent=round(confidence * 100.0, 2),
            confidence_level=confidence_level,
            quality_status=quality_status,
            status_label=status_label,
            recommended_action=recommended_action,
            top_predictions=top_predictions,
            produce_freshness_scores=freshness_scores,
            source=source,
            inspected_at=datetime.now(timezone.utc).isoformat(),
        )

    def inspect_label(
        self,
        class_label: str,
        confidence: float,
        *,
        class_index: int | None = None,
        source: str | None = None,
    ) -> InspectionResult:
        """Inspect a pre-selected ``(class_label, confidence)`` prediction."""
        produce_type, freshness = parse_class_label(class_label)
        score = _validate_confidence(confidence)
        if class_index is None and class_label.strip() in self.class_names:
            class_index = self.class_names.index(class_label.strip())

        confidence_level = classify_confidence(
            score,
            high_threshold=self.high_confidence_threshold,
            medium_threshold=self.medium_confidence_threshold,
        )
        quality_status, status_label, recommended_action = determine_quality_status(
            freshness,
            score,
            high_threshold=self.high_confidence_threshold,
            medium_threshold=self.medium_confidence_threshold,
        )
        return InspectionResult(
            class_index=class_index,
            class_label=class_label.strip(),
            produce_type=produce_type,
            freshness=freshness,
            confidence=round(score, 6),
            confidence_percent=round(score * 100.0, 2),
            confidence_level=confidence_level,
            quality_status=quality_status,
            status_label=status_label,
            recommended_action=recommended_action,
            top_predictions=(),
            produce_freshness_scores=None,
            source=source,
            inspected_at=datetime.now(timezone.utc).isoformat(),
        )

    def inspect_batch(
        self,
        predictions: Sequence[Sequence[float]] | np.ndarray,
        *,
        sources: Sequence[str | None] | None = None,
        from_logits: bool = False,
    ) -> list[InspectionResult]:
        """Inspect a batch of prediction vectors with shape ``(N, C)``."""
        arr = np.asarray(predictions, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"Expected a 2D batch array of shape (N, {len(self.class_names)}), "
                f"got shape {arr.shape}."
            )
        if sources is not None and len(sources) != arr.shape[0]:
            raise ValueError(
                f"Length of sources ({len(sources)}) must match batch size ({arr.shape[0]})."
            )
        results: list[InspectionResult] = []
        for idx in range(arr.shape[0]):
            src = sources[idx] if sources is not None else None
            results.append(
                self.inspect_prediction(arr[idx], source=src, from_logits=from_logits)
            )
        return results

    @staticmethod
    def format_batch_summary(results: Sequence[InspectionResult]) -> str:
        """Render a concise summary table for multiple inspection results."""
        if not results:
            return "No inspection results to display."

        source_names = [res.source or f"sample_{idx}" for idx, res in enumerate(results, start=1)]
        source_width = min(max(len("Source"), max(len(name) for name in source_names)), 40)

        counts: dict[str, int] = {status.value: 0 for status in QualityStatus}
        header = (
            f"{'#':>3}  {'Source':<{source_width}} {'Produce':<13} {'Freshness':<10} "
            f"{'Confidence':>10}  {'Status':<10}"
        )
        line = "-" * len(header)
        rows = [
            "INSPECTION SUMMARY",
            line,
            header,
            line,
        ]
        for idx, (res, source_name) in enumerate(zip(results, source_names), start=1):
            counts[res.quality_status] = counts.get(res.quality_status, 0) + 1
            display_source = source_name[:source_width]
            rows.append(
                f"{idx:>3}  {display_source:<{source_width}} {res.produce_type:<13} {res.freshness:<10} "
                f"{res.confidence_percent:>9.2f}%  {res.quality_status:<10}"
            )
        rows.append(line)
        rows.append(
            f"Total: {len(results)} | "
            f"PASS: {counts['PASS']} | "
            f"REVIEW: {counts['REVIEW']} | "
            f"REJECT: {counts['REJECT']} | "
            f"UNCERTAIN: {counts['UNCERTAIN']}"
        )
        return "\n".join(rows)

    @staticmethod
    def save_results(
        results: InspectionResult | Sequence[InspectionResult],
        output_path: Path | str,
    ) -> Path:
        """Save one or more inspection results to a JSON file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(results, InspectionResult):
            payload: Any = results.to_dict()
        else:
            payload = {
                "total_inspections": len(results),
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "results": [item.to_dict() for item in results],
            }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def inspect_prediction(
    prediction: Sequence[float] | np.ndarray,
    *,
    class_names: Sequence[str] | None = None,
    class_names_path: Path | str = DEFAULT_CLASS_NAMES_PATH,
    source: str | None = None,
    from_logits: bool = False,
    high_confidence_threshold: float = DEFAULT_HIGH_CONFIDENCE_THRESHOLD,
    medium_confidence_threshold: float = DEFAULT_MEDIUM_CONFIDENCE_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
) -> InspectionResult:
    """Convenience wrapper to inspect a single model prediction vector."""
    inspector = FoodQualityInspector(
        class_names=class_names,
        class_names_path=class_names_path,
        high_confidence_threshold=high_confidence_threshold,
        medium_confidence_threshold=medium_confidence_threshold,
        top_k=top_k,
    )
    return inspector.inspect_prediction(prediction, source=source, from_logits=from_logits)


def _build_demo_predictions(class_names: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Create representative probability vectors covering all quality statuses."""
    index = {name: i for i, name in enumerate(class_names)}
    num_classes = len(class_names)

    def make_vector(weights: dict[str, float]) -> np.ndarray:
        vec = np.zeros(num_classes, dtype=np.float64)
        used = sum(weights.values())
        remainder = max(0.0, 1.0 - used)
        other_count = num_classes - len(weights)
        if other_count > 0:
            vec[:] = remainder / other_count
        for label, prob in weights.items():
            vec[index[label]] = prob
        return vec / np.sum(vec)

    vectors = [
        make_vector({"Fresh_Apple": 0.94, "Rotten_Apple": 0.02, "Fresh_Tomato": 0.01}),
        make_vector({"Rotten_Tomato": 0.89, "Fresh_Tomato": 0.05, "Rotten_Apple": 0.02}),
        make_vector({"Fresh_Bellpepper": 0.72, "Rotten_Bellpepper": 0.14, "Fresh_Tomato": 0.05}),
        make_vector({"Rotten_Carrot": 0.67, "Fresh_Carrot": 0.21, "Rotten_Potato": 0.04}),
        make_vector({"Fresh_Mango": 0.44, "Rotten_Mango": 0.31, "Fresh_Orange": 0.11}),
    ]
    sources = [
        "demo_fresh_apple.jpg",
        "demo_rotten_tomato.jpg",
        "demo_bellpepper.jpg",
        "demo_carrot.jpg",
        "demo_ambiguous_mango.jpg",
    ]
    return np.vstack(vectors), sources


def _inspect_json_file(
    inspector: FoodQualityInspector,
    prediction_file: Path,
    *,
    from_logits: bool = False,
) -> list[InspectionResult]:
    """Load predictions from a JSON file and run inspection."""
    payload = json.loads(prediction_file.read_text(encoding="utf-8"))

    if isinstance(payload, dict) and "class_label" in payload and "confidence" in payload:
        return [
            inspector.inspect_label(
                payload["class_label"],
                payload["confidence"],
                source=payload.get("source"),
            )
        ]

    if isinstance(payload, dict) and "predictions" in payload:
        preds = payload["predictions"]
        sources = payload.get("sources")
        return inspector.inspect_batch(preds, sources=sources, from_logits=from_logits)

    if isinstance(payload, list) and payload:
        if isinstance(payload[0], (int, float)):
            return [inspector.inspect_prediction(payload, from_logits=from_logits)]
        if isinstance(payload[0], list):
            return inspector.inspect_batch(payload, from_logits=from_logits)
        if isinstance(payload[0], dict):
            results: list[InspectionResult] = []
            for item in payload:
                if "class_label" in item and "confidence" in item:
                    results.append(
                        inspector.inspect_label(
                            item["class_label"],
                            item["confidence"],
                            source=item.get("source"),
                        )
                    )
                elif "probabilities" in item:
                    results.append(
                        inspector.inspect_prediction(
                            item["probabilities"],
                            source=item.get("source"),
                            from_logits=from_logits,
                        )
                    )
                else:
                    raise ValueError(f"Unsupported prediction record in JSON file: {item!r}")
            return results

    raise ValueError(f"Unsupported prediction JSON format in {prediction_file}")


def inspect_images(
    image_paths: Sequence[str | Path],
    *,
    model: Any | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    inspector: FoodQualityInspector | None = None,
    class_names_path: Path | str = DEFAULT_CLASS_NAMES_PATH,
) -> list[InspectionResult]:
    """Run live TensorFlow model inference on image file(s) and inspect results."""
    if not image_paths:
        raise ValueError("Provide at least one image path to inspect.")

    paths = [Path(p) for p in image_paths]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")

    import tensorflow as tf
    from PIL import Image, UnidentifiedImageError

    active_inspector = inspector or FoodQualityInspector(class_names_path=class_names_path)

    if model is None:
        resolved_model = Path(model_path)
        if not resolved_model.is_file():
            raise FileNotFoundError(f"Model file not found: {resolved_model}")
        active_model = tf.keras.models.load_model(resolved_model, compile=False)
    else:
        active_model = model

    input_shape = active_model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    target_h = int(input_shape[1]) if len(input_shape) == 4 and isinstance(input_shape[1], int) else 224
    target_w = int(input_shape[2]) if len(input_shape) == 4 and isinstance(input_shape[2], int) else 224

    arrays: list[np.ndarray] = []
    sources: list[str] = []
    for path in paths:
        try:
            with Image.open(path) as img:
                rgb = img.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
                arrays.append(np.asarray(rgb, dtype=np.float32))
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Could not read image file {path}: {exc}") from exc
        resolved = path.resolve()
        try:
            display_source = resolved.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            display_source = str(path)
        sources.append(display_source)

    batch = np.stack(arrays, axis=0)
    predictions = active_model.predict(batch, verbose=0)
    return active_inspector.inspect_batch(predictions, sources=sources)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for Task 3.2/3.3 inspection."""
    parser = argparse.ArgumentParser(
        description="FreshVision AI - Food Quality Inspection Logic & Report Export"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--image",
        type=Path,
        nargs="+",
        help="Path(s) to produce image(s) for live TensorFlow model inspection.",
    )
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Run a demonstration across Fresh, Rotten, Review, and Uncertain scenarios.",
    )
    mode.add_argument(
        "--prediction-file",
        type=Path,
        help="Path to a JSON file containing model prediction probabilities or labels.",
    )
    mode.add_argument(
        "--class-label",
        type=str,
        help="Predicted class label (e.g. Fresh_Apple). Requires --confidence.",
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to saved Keras model for --image mode (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        help="Confidence score in [0.0, 1.0] when using --class-label.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Optional image name or source identifier for --class-label mode.",
    )
    parser.add_argument(
        "--class-names",
        type=Path,
        default=DEFAULT_CLASS_NAMES_PATH,
        help=f"Path to class_names.json (default: {DEFAULT_CLASS_NAMES_PATH}).",
    )
    parser.add_argument(
        "--from-logits",
        action="store_true",
        help="Treat prediction vector(s) as unnormalized logits and apply softmax.",
    )
    parser.add_argument(
        "--high-threshold",
        type=float,
        default=DEFAULT_HIGH_CONFIDENCE_THRESHOLD,
        help=f"Minimum confidence for High band (default: {DEFAULT_HIGH_CONFIDENCE_THRESHOLD}).",
    )
    parser.add_argument(
        "--medium-threshold",
        type=float,
        default=DEFAULT_MEDIUM_CONFIDENCE_THRESHOLD,
        help=f"Minimum confidence for Medium band (default: {DEFAULT_MEDIUM_CONFIDENCE_THRESHOLD}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of top predictions to display (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json", "both"),
        default="text",
        help="Output format printed to stdout (default: text).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON file path to save inspection results.",
    )
    parser.add_argument(
        "--text-output",
        type=Path,
        default=None,
        help="Optional text file path to save formatted inspection output.",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=None,
        help="Optional CSV file path to export an Excel-compatible inspection log (Task 3.3.1).",
    )
    parser.add_argument(
        "--pdf-output",
        type=Path,
        default=None,
        help="Optional PDF file path to export a branded inspection report (Task 3.3.2).",
    )
    parser.add_argument(
        "--append-csv",
        action="store_true",
        help="Append rows to --csv-output instead of overwriting an existing CSV log.",
    )
    parser.add_argument(
        "--include-images",
        action="store_true",
        help="Embed local source image thumbnails when exporting --pdf-output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for FreshVision AI inspection and report export."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.class_label is not None and args.confidence is None:
        parser.error("--confidence is required when using --class-label.")

    try:
        inspector = FoodQualityInspector(
            class_names_path=args.class_names,
            high_confidence_threshold=args.high_threshold,
            medium_confidence_threshold=args.medium_threshold,
            top_k=args.top_k,
        )

        if args.image is not None:
            results = inspect_images(
                args.image,
                model_path=args.model,
                inspector=inspector,
                class_names_path=args.class_names,
            )
        elif args.demo:
            demo_preds, demo_sources = _build_demo_predictions(inspector.class_names)
            results = inspector.inspect_batch(demo_preds, sources=demo_sources)
        elif args.prediction_file is not None:
            results = _inspect_json_file(
                inspector,
                args.prediction_file,
                from_logits=args.from_logits,
            )
        else:
            results = [
                inspector.inspect_label(
                    args.class_label,
                    args.confidence,
                    source=args.source,
                )
            ]
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    text_blocks: list[str] = []
    if args.demo:
        text_blocks.append(
            "NOTE: Synthetic demo scenarios exercising every Task 3.2 quality status.\n"
            "  PASS      = High-confidence Fresh  (>= 80%)\n"
            "  REJECT    = High-confidence Rotten (>= 80%)\n"
            "  REVIEW    = Medium confidence      (60% - 79.99%)\n"
            "  UNCERTAIN = Low confidence         (< 60%)\n"
            "These are intentional demo inputs, not failed model tests."
        )
    text_blocks.extend(res.format_report() for res in results)
    if len(results) > 1:
        text_blocks.append(inspector.format_batch_summary(results))
    formatted_text = "\n\n".join(text_blocks)

    if args.text_output is not None:
        args.text_output.parent.mkdir(parents=True, exist_ok=True)
        args.text_output.write_text(formatted_text + "\n", encoding="utf-8")

    if args.output is not None:
        payload: InspectionResult | list[InspectionResult] = (
            results[0] if len(results) == 1 else results
        )
        inspector.save_results(payload, args.output)

    if args.csv_output is not None or args.pdf_output is not None:
        try:
            from src.report_generator import ReportGenerationError, export_inspection_reports

            exported = export_inspection_reports(
                results,
                csv_path=args.csv_output,
                pdf_path=args.pdf_output,
                append_csv=args.append_csv,
                include_images=args.include_images,
            )
            if args.format == "text":
                for kind, out_path in exported.items():
                    print(f"Saved {kind.upper()} report: {out_path} ({out_path.stat().st_size} bytes)")
        except (ValueError, TypeError, ReportGenerationError, OSError) as exc:
            print(f"Error generating report: {exc}", file=sys.stderr)
            return 1

    if args.format in ("text", "both"):
        print(formatted_text)

    if args.format in ("json", "both"):
        if len(results) == 1:
            print(results[0].to_json())
        else:
            print(
                json.dumps(
                    {
                        "total_inspections": len(results),
                        "results": [item.to_dict() for item in results],
                    },
                    indent=2,
                )
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
