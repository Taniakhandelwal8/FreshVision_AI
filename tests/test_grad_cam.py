"""Unit and integration tests for Subtask 3.1.1: src/grad_cam.py."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.grad_cam import (  # noqa: E402
    DEFAULT_CLASS_NAMES_PATH,
    DEFAULT_MODEL_PATH,
    GradCAM,
    compute_gradcam_heatmap,
    find_last_conv_layer,
    generate_gradcam,
    load_class_names,
    load_model,
    main,
    preprocess_image_input,
)


def _build_tiny_nested_cnn(num_classes: int = 4) -> tf.keras.Model:
    """Create a fast synthetic nested CNN mirroring FreshVision_EfficientNetB0."""
    inner_in = tf.keras.Input(shape=(32, 32, 3), name="inner_input")
    x = tf.keras.layers.Conv2D(4, (3, 3), padding="same", activation="relu", name="conv1")(inner_in)
    x = tf.keras.layers.Conv2D(6, (3, 3), padding="same", name="last_conv")(x)
    x = tf.keras.layers.BatchNormalization(name="last_bn")(x)
    x = tf.keras.layers.Activation("relu", name="last_activation")(x)
    backbone = tf.keras.Model(inputs=inner_in, outputs=x, name="tiny_backbone")

    inputs = tf.keras.Input(shape=(32, 32, 3), name="input_image")
    feats = backbone(inputs, training=False)
    pooled = tf.keras.layers.GlobalAveragePooling2D(name="gap")(feats)
    dropped = tf.keras.layers.Dropout(0.1, name="drop")(pooled)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="clf")(dropped)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="TinyNestedCNN")


def _build_tiny_flat_cnn(num_classes: int = 3) -> tf.keras.Model:
    """Create a flat CNN without a nested backbone."""
    inputs = tf.keras.Input(shape=(32, 32, 3), name="input_image")
    x = tf.keras.layers.Conv2D(4, (3, 3), padding="same", activation="relu", name="flat_conv")(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="clf")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="TinyFlatCNN")


class TestGradCAMUnit(unittest.TestCase):
    """Fast unit tests for Grad-CAM helpers, validation, and GradientTape flow."""

    def test_find_last_conv_layer_nested_and_flat(self) -> None:
        nested = _build_tiny_nested_cnn()
        self.assertEqual(find_last_conv_layer(nested), ("last_conv", "tiny_backbone"))
        self.assertEqual(
            find_last_conv_layer(nested, preferred_backbone="tiny_backbone"),
            ("last_conv", "tiny_backbone"),
        )

        flat = _build_tiny_flat_cnn()
        self.assertEqual(find_last_conv_layer(flat), ("flat_conv", None))

    def test_find_last_conv_layer_error_without_conv(self) -> None:
        inp = tf.keras.Input(shape=(8,))
        out = tf.keras.layers.Dense(2, activation="softmax")(inp)
        mlp = tf.keras.Model(inp, out)
        with self.assertRaises(ValueError):
            find_last_conv_layer(mlp)

    def test_compute_gradcam_heatmap_math_and_normalization(self) -> None:
        # 1x2x2x2 feature maps and gradients
        conv = np.array(
            [
                [
                    [[1.0, 2.0], [3.0, 0.0]],
                    [[-5.0, 0.0], [0.0, 1.0]],
                ]
            ],
            dtype=np.float32,
        )
        grads = np.ones_like(conv, dtype=np.float32)  # channel weights = [1.0, 1.0]
        heatmap, weights = compute_gradcam_heatmap(conv, grads)

        self.assertEqual(weights.shape, (2,))
        np.testing.assert_allclose(weights, [1.0, 1.0], atol=1e-6)
        self.assertEqual(heatmap.shape, (2, 2))
        self.assertEqual(heatmap.dtype, np.float32)
        # Raw weighted sum = [[3, 3], [-5, 1]] -> ReLU [[3, 3], [0, 1]] -> norm [[1, 1], [0, 1/3]]
        expected = np.array([[1.0, 1.0], [0.0, 1.0 / 3.0]], dtype=np.float32)
        np.testing.assert_allclose(heatmap, expected, atol=1e-6)

    def test_compute_gradcam_heatmap_all_negative_returns_zeros_not_nan(self) -> None:
        conv = np.full((1, 4, 4, 3), -2.0, dtype=np.float32)
        grads = np.ones_like(conv, dtype=np.float32)
        heatmap, _ = compute_gradcam_heatmap(conv, grads)
        self.assertTrue(np.all(np.isfinite(heatmap)))
        np.testing.assert_allclose(heatmap, np.zeros((4, 4), dtype=np.float32))

    def test_compute_gradcam_heatmap_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            compute_gradcam_heatmap(np.zeros((4, 4, 3)), np.zeros((4, 4, 3)))
        with self.assertRaises(ValueError):
            compute_gradcam_heatmap(np.zeros((1, 4, 4, 3)), np.zeros((1, 4, 4, 2)))
        bad = np.zeros((1, 2, 2, 1), dtype=np.float32)
        bad[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            compute_gradcam_heatmap(bad, np.ones_like(bad))

    def test_preprocess_image_input_variants_and_errors(self) -> None:
        pil_img = Image.new("RGB", (64, 48), color=(120, 200, 80))
        batch_pil = preprocess_image_input(pil_img, target_size=(32, 32))
        self.assertEqual(batch_pil.shape, (1, 32, 32, 3))
        self.assertEqual(batch_pil.dtype, np.float32)
        self.assertGreaterEqual(float(batch_pil.min()), 0.0)
        self.assertLessEqual(float(batch_pil.max()), 255.0)

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample.png"
            pil_img.save(img_path)
            batch_path = preprocess_image_input(img_path, target_size=(32, 32))
            self.assertEqual(batch_path.shape, (1, 32, 32, 3))

            bad_file = Path(tmp) / "corrupt.jpg"
            bad_file.write_bytes(b"not-an-image")
            with self.assertRaises(ValueError):
                preprocess_image_input(bad_file, target_size=(32, 32))

        with self.assertRaises(FileNotFoundError):
            preprocess_image_input("nonexistent_image.jpg", target_size=(32, 32))
        with self.assertRaises(ValueError):
            preprocess_image_input(np.zeros((32, 32), dtype=np.float32), target_size=(32, 32))
        with self.assertRaises(ValueError):
            preprocess_image_input(np.zeros((32, 32, 4), dtype=np.float32), target_size=(32, 32))
        with self.assertRaises(ValueError):
            preprocess_image_input(np.zeros((2, 32, 32, 3), dtype=np.float32), target_size=(32, 32))
        with self.assertRaises(ValueError):
            preprocess_image_input(np.zeros((32, 32, 3), dtype=bool), target_size=(32, 32))
        with self.assertRaises(ValueError):
            preprocess_image_input(np.full((32, 32, 3), np.nan, dtype=np.float32), target_size=(32, 32))
        with self.assertRaises(TypeError):
            preprocess_image_input(12345, target_size=(32, 32))  # type: ignore[arg-type]

    def test_gradcam_nested_and_flat_models(self) -> None:
        rng = np.random.default_rng(7)
        image = rng.uniform(0.0, 255.0, size=(32, 32, 3)).astype(np.float32)

        nested = _build_tiny_nested_cnn(num_classes=4)
        cam_nested = GradCAM(nested, class_names=["A", "B", "C", "D"], use_pre_softmax=True)
        res_pre = cam_nested.generate(image)
        self.assertEqual(res_pre.layer_name, "last_conv")
        self.assertEqual(res_pre.backbone_name, "tiny_backbone")
        self.assertTrue(res_pre.used_pre_softmax)
        self.assertEqual(res_pre.heatmap.shape, (32, 32))
        self.assertEqual(res_pre.feature_map_shape, (1, 32, 32, 6))
        self.assertEqual(res_pre.gradients_shape, (1, 32, 32, 6))
        self.assertEqual(res_pre.weights_shape, (6,))
        self.assertGreaterEqual(float(res_pre.heatmap.min()), 0.0)
        self.assertLessEqual(float(res_pre.heatmap.max()), 1.0)
        self.assertAlmostEqual(float(res_pre.predictions.sum()), 1.0, places=5)

        # Verify custom class index and post-softmax mode
        cam_post = GradCAM(nested, use_pre_softmax=False)
        res_post = cam_post.generate(image, class_index=2)
        self.assertFalse(res_post.used_pre_softmax)
        self.assertEqual(res_post.target_class_index, 2)

        # Invalid class index and invalid layer name
        with self.assertRaises(ValueError):
            cam_nested.generate(image, class_index=99)
        with self.assertRaises(ValueError):
            cam_nested.generate(image, class_index=-1)
        with self.assertRaises(ValueError):
            GradCAM(nested, layer_name="does_not_exist")

        # Flat model
        flat = _build_tiny_flat_cnn(num_classes=3)
        res_flat = generate_gradcam(flat, image)
        self.assertEqual(res_flat.layer_name, "flat_conv")
        self.assertIsNone(res_flat.backbone_name)
        self.assertEqual(res_flat.heatmap.shape, (32, 32))


@unittest.skipUnless(
    DEFAULT_MODEL_PATH.is_file() and (PROJECT_ROOT / "reports" / "preprocessing_preview.jpg").is_file(),
    "Saved FreshVision model or sample image not available.",
)
class TestGradCAMFreshVisionModel(unittest.TestCase):
    """Integration tests against the real fine-tuned EfficientNet-B0 model."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_model(DEFAULT_MODEL_PATH)
        cls.class_names = load_class_names(DEFAULT_CLASS_NAMES_PATH)
        cls.gradcam = GradCAM(cls.model, class_names=cls.class_names, use_pre_softmax=True)

    def test_detects_final_conv_layer_top_conv(self) -> None:
        layer_name, backbone_name = find_last_conv_layer(self.model)
        self.assertEqual(backbone_name, "efficientnetb0")
        self.assertEqual(layer_name, "top_conv")

    def test_predictions_match_original_model(self) -> None:
        sample_path = PROJECT_ROOT / "reports" / "preprocessing_preview.jpg"
        batch = preprocess_image_input(sample_path, target_size=(224, 224))
        expected_probs = self.model.predict(batch, verbose=0)[0]

        result = self.gradcam.generate(sample_path)
        np.testing.assert_allclose(result.predictions, expected_probs, atol=1e-5)

    def test_generates_normalized_gradcam_for_sample_images(self) -> None:
        sample_paths = [
            PROJECT_ROOT / "reports" / "preprocessing_preview.jpg",
            PROJECT_ROOT / "reports" / "augmentation_preview.jpg",
        ]
        for sample_path in sample_paths:
            with self.subTest(image=sample_path.name):
                result = self.gradcam.generate(sample_path)
                self.assertEqual(result.layer_name, "top_conv")
                self.assertEqual(result.backbone_name, "efficientnetb0")
                self.assertEqual(result.feature_map_shape, (1, 7, 7, 1280))
                self.assertEqual(result.gradients_shape, (1, 7, 7, 1280))
                self.assertEqual(result.weights_shape, (1280,))
                self.assertEqual(result.heatmap.shape, (7, 7))
                self.assertTrue(np.all(np.isfinite(result.heatmap)))
                self.assertGreaterEqual(float(result.heatmap.min()), 0.0)
                self.assertLessEqual(float(result.heatmap.max()), 1.0)
                # Ensure non-degenerate Grad-CAM activation on real produce images
                self.assertAlmostEqual(float(result.heatmap.max()), 1.0, places=5)
                self.assertGreater(float(result.heatmap.mean()), 0.0)
                self.assertEqual(result.predicted_class_label, "Fresh_Apple")
                self.assertGreater(result.confidence, 0.80)

    def test_cli_missing_image_returns_nonzero(self) -> None:
        rc = main(["--image", "does_not_exist.jpg"])
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
