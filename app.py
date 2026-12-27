"""FreshVision AI - Flask Application Configuration, Model Loading, and Prediction API.

Configures the Flask application using the factory pattern (``create_app``),
loads the already-trained EfficientNet-B0 food freshness model
(``models/freshvision_efficientnet_finetuned.keras``) together with its class
labels (``models/class_names.json``), and exposes the image upload prediction
endpoint (Task 4.1.2).

Endpoints:
    GET  /          Basic landing endpoint confirming app and model status.
    GET  /health    Detailed health endpoint with model schema metadata.
    POST /predict   Upload a produce image and return prediction JSON.

Run:
    python app.py
    # or:
    python -m flask --app app run
"""

from __future__ import annotations

import io
import logging
import os
import threading
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from src.food_quality_inspector import (
    DEFAULT_CLASS_NAMES_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    FoodQualityInspector,
    load_class_names,
)

PROJECT_ROOT = Path(__file__).resolve().parent
APP_NAME = "FreshVision AI"
APP_SUBTITLE = "Intelligent Food Freshness Detection and Quality Inspection System"
DEFAULT_ALLOWED_EXTENSIONS = frozenset(
    {"jpg", "jpeg", "png", "bmp", "webp", "gif", "tif", "tiff"}
)

logger = logging.getLogger("freshvision.flask")


def _extract_shape(shape: Any) -> list[int | None] | None:
    """Convert a Keras input/output shape tuple into a JSON-serializable list."""
    if isinstance(shape, list) and shape:
        shape = shape[0]
    if not isinstance(shape, tuple):
        return None
    return [int(dim) if isinstance(dim, int) else None for dim in shape]


def load_trained_model(
    model_path: Path | str,
    class_names: list[str] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load the trained Keras food freshness model and verify its output schema.

    Raises:
        FileNotFoundError: If ``model_path`` does not exist.
        ValueError: If the model output class count does not match ``class_names``.
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trained model file not found: {path}")

    # Suppress verbose C++ info logs while preserving real errors.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    model = tf.keras.models.load_model(path, compile=False)

    input_shape = _extract_shape(model.input_shape)
    output_shape = _extract_shape(model.output_shape)
    output_classes = output_shape[-1] if output_shape else None

    if class_names is not None and output_classes is not None and output_classes != len(class_names):
        raise ValueError(
            f"Model output class count ({output_classes}) does not match "
            f"class_names.json length ({len(class_names)})."
        )

    try:
        display_path = path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        display_path = str(path)

    metadata: dict[str, Any] = {
        "loaded": True,
        "model_name": model.name,
        "model_path": display_path,
        "input_shape": input_shape,
        "output_shape": output_shape,
        "class_count": output_classes,
    }
    return model, metadata


def _is_allowed_filename(filename: str, allowed_extensions: frozenset[str] | set[str]) -> bool:
    """Check whether ``filename`` has an extension in ``allowed_extensions``."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in {e.lower().lstrip(".") for e in allowed_extensions}


def preprocess_uploaded_image(
    file_bytes: bytes,
    target_size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Decode and preprocess uploaded image bytes to ``(1, H, W, 3)`` float32.

    Pixel values remain in ``[0.0, 255.0]`` because ``FreshVision_EfficientNetB0``
    includes built-in ``rescaling`` and ``normalization`` layers inside its
    EfficientNet-B0 backbone.
    """
    if not file_bytes:
        raise ValueError("Uploaded image file is empty.")

    target_h, target_w = int(target_size[0]), int(target_size[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Invalid target image size: {target_size!r}.")

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.load()
            rgb = img.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
            arr = np.asarray(rgb, dtype=np.float32)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded file is not a valid or readable image.") from exc

    if arr.shape != (target_h, target_w, 3):
        raise ValueError(f"Unexpected preprocessed image shape: {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Preprocessed image contains invalid numeric values.")

    return np.expand_dims(arr, axis=0)


def create_app(test_config: Mapping[str, Any] | None = None) -> Flask:
    """Create and configure the FreshVision AI Flask application."""
    app = Flask(__name__)
    app.json.sort_keys = False

    # Base configuration for FreshVision AI
    app.config.from_mapping(
        APP_NAME=APP_NAME,
        APP_SUBTITLE=APP_SUBTITLE,
        SECRET_KEY=os.environ.get(
            "FRESHVISION_SECRET_KEY",
            "freshvision-dev-secret-change-in-production",
        ),
        MODEL_PATH=Path(os.environ.get("FRESHVISION_MODEL_PATH", DEFAULT_MODEL_PATH)),
        CLASS_NAMES_PATH=Path(
            os.environ.get("FRESHVISION_CLASS_NAMES_PATH", DEFAULT_CLASS_NAMES_PATH)
        ),
        OUTPUT_FOLDER=DEFAULT_OUTPUT_DIR,
        UPLOAD_FOLDER=DEFAULT_OUTPUT_DIR / "uploads",
        ALLOWED_EXTENSIONS=DEFAULT_ALLOWED_EXTENSIONS,
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,  # 16 MB upload limit
        IMAGE_SIZE=(224, 224),
        LOAD_MODEL_ON_STARTUP=True,
    )

    if test_config is not None:
        app.config.update(test_config)

    # Ensure runtime output directories exist
    Path(app.config["OUTPUT_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)

    # Load class names from models/class_names.json
    class_names_path = Path(app.config["CLASS_NAMES_PATH"])
    class_names = load_class_names(class_names_path)

    # Load the trained food freshness model on startup when enabled
    model: Any | None = None
    model_path = Path(app.config["MODEL_PATH"])
    model_metadata: dict[str, Any] = {
        "loaded": False,
        "model_name": None,
        "model_path": str(model_path),
        "input_shape": None,
        "output_shape": None,
        "class_count": len(class_names),
    }

    if app.config["LOAD_MODEL_ON_STARTUP"]:
        model, model_metadata = load_trained_model(model_path, class_names=class_names)
        logger.info(
            "Loaded model '%s' from %s (%s -> %s)",
            model_metadata["model_name"],
            model_metadata["model_path"],
            model_metadata["input_shape"],
            model_metadata["output_shape"],
        )

    # Expose loaded model, inspector, lock, and metadata cleanly via app.extensions
    app.extensions["freshvision"] = {
        "model": model,
        "class_names": class_names,
        "model_metadata": model_metadata,
        "inspector": FoodQualityInspector(class_names=class_names),
        "predict_lock": threading.Lock(),
    }

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_exc: RequestEntityTooLarge):
        max_mb = app.config["MAX_CONTENT_LENGTH"] / (1024 * 1024)
        return (
            jsonify(
                {
                    "error": f"Uploaded file exceeds the maximum allowed size ({max_mb:.0f} MB)."
                }
            ),
            413,
        )

    @app.get("/")
    def index():
        """Serve the FreshVision AI image-upload web interface."""
        state = app.extensions["freshvision"]
        meta = state["model_metadata"]
        allowed_display = ", ".join(sorted(app.config["ALLOWED_EXTENSIONS"]))
        max_size_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        return render_template(
            "index.html",
            app_name=app.config["APP_NAME"],
            app_subtitle=app.config["APP_SUBTITLE"],
            model_loaded=meta["loaded"],
            model_name=meta["model_name"],
            class_count=len(state["class_names"]),
            allowed_extensions_display=allowed_display,
            max_size_mb=max_size_mb,
        )

    @app.get("/health")
    def health():
        """Health endpoint reporting detailed Flask config and loaded model status."""
        state = app.extensions["freshvision"]
        meta = state["model_metadata"]
        http_status = 200 if meta["loaded"] else 503
        return (
            jsonify(
                {
                    "status": "ok" if meta["loaded"] else "model_not_loaded",
                    "app": app.config["APP_NAME"],
                    "model": meta,
                    "class_names": state["class_names"],
                    "image_size": list(app.config["IMAGE_SIZE"]),
                    "max_content_length_bytes": app.config["MAX_CONTENT_LENGTH"],
                    "allowed_extensions": sorted(app.config["ALLOWED_EXTENSIONS"]),
                }
            ),
            http_status,
        )

    @app.post("/predict")
    def predict():
        """Validate an uploaded image, preprocess to 224x224, and predict freshness."""
        state = app.extensions["freshvision"]
        active_model = state["model"]
        if active_model is None:
            return (
                jsonify(
                    {
                        "error": "Model is not loaded. Cannot process predictions right now."
                    }
                ),
                503,
            )

        # Accept 'file' (standard) or 'image' form-data field.
        # Avoid truthiness check (`or`) because FileStorage.__bool__ is False for empty filenames.
        if "file" in request.files:
            uploaded = request.files["file"]
        elif "image" in request.files:
            uploaded = request.files["image"]
        else:
            uploaded = None
        if uploaded is None:
            return (
                jsonify(
                    {
                        "error": "No image file provided. Upload a file using the 'file' (or 'image') form field."
                    }
                ),
                400,
            )

        raw_filename = (uploaded.filename or "").strip()
        if not raw_filename:
            return jsonify({"error": "No image file selected (empty filename)."}), 400

        allowed = app.config["ALLOWED_EXTENSIONS"]
        if not _is_allowed_filename(raw_filename, allowed):
            allowed_list = ", ".join(sorted(allowed))
            return (
                jsonify(
                    {
                        "error": f"Unsupported file format for '{raw_filename}'. Allowed extensions: {allowed_list}."
                    }
                ),
                400,
            )

        safe_name = secure_filename(raw_filename) or "uploaded_image"
        try:
            file_bytes = uploaded.read()
            image_batch = preprocess_uploaded_image(
                file_bytes,
                target_size=tuple(app.config["IMAGE_SIZE"]),
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        try:
            with state["predict_lock"]:
                raw_predictions = active_model.predict(image_batch, verbose=0)
            pred_array = np.asarray(raw_predictions, dtype=np.float64)
            if pred_array.ndim != 2 or pred_array.shape[0] < 1:
                raise ValueError(
                    f"Model returned unexpected prediction shape: {pred_array.shape}."
                )
            inspection = state["inspector"].inspect_prediction(
                pred_array[0],
                source=safe_name,
            )
        except Exception:
            logger.exception("Prediction failed for uploaded image '%s'", safe_name)
            return (
                jsonify(
                    {
                        "error": "Failed to generate prediction for the uploaded image."
                    }
                ),
                500,
            )

        return (
            jsonify(
                {
                    "filename": safe_name,
                    "predicted_class": inspection.class_label,
                    "produce_type": inspection.produce_type,
                    "freshness": inspection.freshness,
                    "confidence": inspection.confidence,
                    "confidence_percent": inspection.confidence_percent,
                    "confidence_level": inspection.confidence_level,
                    "quality_status": inspection.quality_status,
                    "status_label": inspection.status_label,
                    "class_index": inspection.class_index,
                    "top_predictions": [item.to_dict() for item in inspection.top_predictions],
                }
            ),
            200,
        )

    return app


def main() -> int:
    """Run the configured FreshVision AI Flask development server."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    host = os.environ.get("FRESHVISION_HOST", "127.0.0.1")
    port = int(os.environ.get("FRESHVISION_PORT", "5000"))
    debug = os.environ.get("FRESHVISION_DEBUG", "0").lower() in ("1", "true", "yes")

    flask_app = create_app()
    flask_app.run(host=host, port=port, debug=debug, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
