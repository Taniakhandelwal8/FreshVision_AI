"""Verification tests for Task 4.1.1: Flask configuration and model loading."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app, load_trained_model, preprocess_uploaded_image  # noqa: E402
from src.food_quality_inspector import DEFAULT_MODEL_PATH  # noqa: E402

SAMPLE_RED_APPLE = PROJECT_ROOT / "reports" / "preprocessing_preview.jpg"
SAMPLE_GREEN_APPLE = PROJECT_ROOT / "reports" / "augmentation_preview.jpg"


def _make_image_bytes(
    size: tuple[int, int] = (320, 240),
    mode: str = "RGB",
    fmt: str = "PNG",
    color: tuple[int, ...] | int = (120, 180, 60),
) -> bytes:
    img = Image.new(mode, size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class _FailingMockModel:
    """Stub model that raises during predict() to verify HTTP 500 handling."""

    def predict(self, _batch, verbose=0):
        raise RuntimeError("Simulated inference crash")


class _BadShapeMockModel:
    """Stub model returning an invalid output shape."""

    def predict(self, _batch, verbose=0):
        return np.zeros((1, 5), dtype=np.float32)


class TestFlaskAppConfig(unittest.TestCase):
    """Tests for Flask configuration, directories, and error handling."""

    def test_config_without_startup_model_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            app = create_app(
                {
                    "TESTING": True,
                    "LOAD_MODEL_ON_STARTUP": False,
                    "OUTPUT_FOLDER": tmp_dir / "outputs",
                    "UPLOAD_FOLDER": tmp_dir / "uploads",
                }
            )
            self.assertTrue((tmp_dir / "outputs").is_dir())
            self.assertTrue((tmp_dir / "uploads").is_dir())
            self.assertEqual(app.config["APP_NAME"], "FreshVision AI")
            self.assertEqual(app.config["IMAGE_SIZE"], (224, 224))
            self.assertEqual(app.config["MAX_CONTENT_LENGTH"], 16 * 1024 * 1024)
            self.assertIn("jpg", app.config["ALLOWED_EXTENSIONS"])
            self.assertIn("png", app.config["ALLOWED_EXTENSIONS"])

            client = app.test_client()
            root_resp = client.get("/")
            self.assertEqual(root_resp.status_code, 200)
            self.assertIn("text/html", root_resp.content_type)
            root_html = root_resp.get_data(as_text=True)
            self.assertIn("FreshVision AI", root_html)
            self.assertIn("Model Not Loaded", root_html)
            self.assertIn('id="uploadForm"', root_html)
            self.assertIn("/predict", root_html)

            health_resp = client.get("/health")
            self.assertEqual(health_resp.status_code, 503)
            self.assertEqual(health_resp.get_json()["status"], "model_not_loaded")

    def test_missing_model_path_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_trained_model(PROJECT_ROOT / "models" / "does_not_exist.keras")


@unittest.skipUnless(DEFAULT_MODEL_PATH.is_file(), "Trained Keras model file not found.")
class TestFlaskTrainedModelLoading(unittest.TestCase):
    """Integration test verifying Flask loads the real trained EfficientNet-B0 model."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        tmp_dir = Path(cls._tmp.name)
        cls.app = create_app(
            {
                "TESTING": True,
                "LOAD_MODEL_ON_STARTUP": True,
                "OUTPUT_FOLDER": tmp_dir / "outputs",
                "UPLOAD_FOLDER": tmp_dir / "uploads",
            }
        )
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_model_loaded_in_app_extensions(self) -> None:
        state = self.app.extensions["freshvision"]
        self.assertIsNotNone(state["model"])
        self.assertEqual(len(state["class_names"]), 20)
        self.assertIn("Fresh_Apple", state["class_names"])
        self.assertIn("Rotten_Tomato", state["class_names"])

        meta = state["model_metadata"]
        self.assertTrue(meta["loaded"])
        self.assertEqual(meta["model_name"], "FreshVision_EfficientNetB0")
        self.assertEqual(meta["model_path"], "models/freshvision_efficientnet_finetuned.keras")
        self.assertEqual(meta["input_shape"], [None, 224, 224, 3])
        self.assertEqual(meta["output_shape"], [None, 20])
        self.assertEqual(meta["class_count"], 20)

    def test_root_and_health_endpoints_report_loaded_model(self) -> None:
        root_resp = self.client.get("/")
        self.assertEqual(root_resp.status_code, 200)
        self.assertIn("text/html", root_resp.content_type)
        root_html = root_resp.get_data(as_text=True)
        self.assertIn("FreshVision AI", root_html)
        self.assertIn("Model Ready", root_html)
        self.assertIn("20 classes", root_html)
        self.assertIn('type="file"', root_html)
        self.assertIn("/predict", root_html)
        self.assertIn("FormData", root_html)

        health_resp = self.client.get("/health")
        self.assertEqual(health_resp.status_code, 200)
        health_data = health_resp.get_json()
        self.assertEqual(health_data["status"], "ok")
        self.assertTrue(health_data["model"]["loaded"])
        self.assertEqual(health_data["model"]["output_shape"], [None, 20])
        self.assertEqual(len(health_data["class_names"]), 20)

    def test_mismatched_class_names_count_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            load_trained_model(DEFAULT_MODEL_PATH, class_names=["Fresh_Apple", "Rotten_Apple"])

    def test_predict_real_model_with_file_and_image_fields(self) -> None:
        # 1. Standard 'file' field on red apple image
        with SAMPLE_RED_APPLE.open("rb") as handle:
            resp = self.client.post(
                "/predict",
                data={"file": (handle, "red_apple.jpg")},
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["filename"], "red_apple.jpg")
        self.assertEqual(data["predicted_class"], "Fresh_Apple")
        self.assertEqual(data["produce_type"], "Apple")
        self.assertEqual(data["freshness"], "Fresh")
        self.assertGreater(data["confidence"], 0.80)
        self.assertLessEqual(data["confidence"], 1.0)
        self.assertAlmostEqual(data["confidence_percent"], round(data["confidence"] * 100.0, 2), places=1)
        self.assertEqual(data["quality_status"], "PASS")
        self.assertEqual(len(data["top_predictions"]), 3)

        # 2. Alias 'image' field on green apple image
        with SAMPLE_GREEN_APPLE.open("rb") as handle:
            resp2 = self.client.post(
                "/predict",
                data={"image": (handle, "green_apple.jpg")},
                content_type="multipart/form-data",
            )
        self.assertEqual(resp2.status_code, 200)
        data2 = resp2.get_json()
        self.assertEqual(data2["filename"], "green_apple.jpg")
        self.assertEqual(data2["predicted_class"], "Fresh_Apple")
        self.assertEqual(data2["freshness"], "Fresh")
        self.assertGreater(data2["confidence"], 0.80)

    def test_predict_error_cases(self) -> None:
        # Missing file field
        resp = self.client.post("/predict", data={}, content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("No image file provided", resp.get_json()["error"])

        # Empty filename
        resp = self.client.post(
            "/predict",
            data={"file": (io.BytesIO(b"abc"), "")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("empty filename", resp.get_json()["error"])

        # Invalid extensions
        for bad_name in ("notes.txt", "script.exe", "noextension"):
            with self.subTest(filename=bad_name):
                resp = self.client.post(
                    "/predict",
                    data={"file": (io.BytesIO(b"data"), bad_name)},
                    content_type="multipart/form-data",
                )
                self.assertEqual(resp.status_code, 400)
                self.assertIn("Unsupported file format", resp.get_json()["error"])

        # Empty file body with valid extension
        resp = self.client.post(
            "/predict",
            data={"file": (io.BytesIO(b""), "empty.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("empty", resp.get_json()["error"])

        # Corrupt / non-image bytes disguised as JPEG
        resp = self.client.post(
            "/predict",
            data={"file": (io.BytesIO(b"not-a-real-jpeg"), "fake.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("not a valid or readable image", resp.get_json()["error"])


class TestFlaskPredictUnitAndErrors(unittest.TestCase):
    """Fast unit tests for preprocessing, 503/413/500 handlers."""

    def test_preprocess_uploaded_image_resizes_and_converts_modes(self) -> None:
        rgba_bytes = _make_image_bytes(size=(400, 300), mode="RGBA", fmt="PNG", color=(10, 200, 30, 255))
        batch_rgba = preprocess_uploaded_image(rgba_bytes, target_size=(224, 224))
        self.assertEqual(batch_rgba.shape, (1, 224, 224, 3))
        self.assertEqual(batch_rgba.dtype, np.float32)

        gray_bytes = _make_image_bytes(size=(100, 150), mode="L", fmt="PNG", color=128)
        batch_gray = preprocess_uploaded_image(gray_bytes, target_size=(224, 224))
        self.assertEqual(batch_gray.shape, (1, 224, 224, 3))
        self.assertEqual(batch_gray.dtype, np.float32)

        with self.assertRaises(ValueError):
            preprocess_uploaded_image(b"", target_size=(224, 224))
        with self.assertRaises(ValueError):
            preprocess_uploaded_image(b"corrupt-bytes", target_size=(224, 224))

    def test_predict_returns_503_when_model_not_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            app = create_app(
                {
                    "TESTING": True,
                    "LOAD_MODEL_ON_STARTUP": False,
                    "OUTPUT_FOLDER": tmp_dir / "outputs",
                    "UPLOAD_FOLDER": tmp_dir / "uploads",
                }
            )
            client = app.test_client()
            img_bytes = _make_image_bytes(size=(32, 32), fmt="JPEG")
            resp = client.post(
                "/predict",
                data={"file": (io.BytesIO(img_bytes), "apple.jpg")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 503)
            self.assertIn("Model is not loaded", resp.get_json()["error"])

    def test_predict_returns_413_on_oversized_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            app = create_app(
                {
                    "TESTING": True,
                    "LOAD_MODEL_ON_STARTUP": False,
                    "MAX_CONTENT_LENGTH": 64,
                    "OUTPUT_FOLDER": tmp_dir / "outputs",
                    "UPLOAD_FOLDER": tmp_dir / "uploads",
                }
            )
            app.extensions["freshvision"]["model"] = _FailingMockModel()
            client = app.test_client()
            resp = client.post(
                "/predict",
                data={"file": (io.BytesIO(b"x" * 200), "big.jpg")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 413)
            self.assertIn("maximum allowed size", resp.get_json()["error"])

    def test_predict_returns_500_on_model_error_or_bad_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            app = create_app(
                {
                    "TESTING": True,
                    "LOAD_MODEL_ON_STARTUP": False,
                    "OUTPUT_FOLDER": tmp_dir / "outputs",
                    "UPLOAD_FOLDER": tmp_dir / "uploads",
                }
            )
            client = app.test_client()
            img_bytes = _make_image_bytes(size=(32, 32), fmt="JPEG")

            app.extensions["freshvision"]["model"] = _FailingMockModel()
            with self.assertLogs("freshvision.flask", level="ERROR"):
                resp = client.post(
                    "/predict",
                    data={"file": (io.BytesIO(img_bytes), "apple.jpg")},
                    content_type="multipart/form-data",
                )
            self.assertEqual(resp.status_code, 500)
            self.assertIn("Failed to generate prediction", resp.get_json()["error"])

            app.extensions["freshvision"]["model"] = _BadShapeMockModel()
            with self.assertLogs("freshvision.flask", level="ERROR"):
                resp2 = client.post(
                    "/predict",
                    data={"file": (io.BytesIO(img_bytes), "apple.jpg")},
                    content_type="multipart/form-data",
                )
            self.assertEqual(resp2.status_code, 500)
            self.assertIn("Failed to generate prediction", resp2.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
