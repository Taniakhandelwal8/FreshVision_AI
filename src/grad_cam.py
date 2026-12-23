"""Grad-CAM implementation using TensorFlow GradientTape (Subtask 3.1.1).

Generates normalized class activation heatmaps in ``[0.0, 1.0]`` for the
FreshVision AI EfficientNet-B0 model (or any compatible Keras CNN model).

Architecture note (FreshVision_EfficientNetB0):
    input_image (224, 224, 3) [float32, pixel range 0..255]
        -> efficientnetb0 (nested Functional backbone; includes built-in
           ``rescaling`` and ``normalization`` layers)
           ... -> ``top_conv`` (7, 7, 1280)   <-- final Conv2D layer
               -> ``top_bn`` (7, 7, 1280)
               -> ``top_activation`` (7, 7, 1280)
        -> global_average_pooling (1280)
        -> dropout (1280)
        -> classification_output Dense(20, activation="softmax")

Because ``efficientnetb0`` is a nested Functional model in Keras 3, this
module builds the feature-extraction subgraph inside the backbone directly
and executes the classification head inside ``tf.GradientTape`` so gradients
flow reliably back to ``top_conv``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "freshvision_efficientnet_finetuned.keras"
DEFAULT_CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"
DEFAULT_IMG_SIZE = (224, 224)

CONV_LAYER_TYPES = (
    tf.keras.layers.Conv2D,
    tf.keras.layers.DepthwiseConv2D,
    tf.keras.layers.SeparableConv2D,
    tf.keras.layers.Conv2DTranspose,
)


@dataclass(frozen=True)
class GradCAMResult:
    """Output produced by a single Grad-CAM computation."""

    heatmap: np.ndarray
    predicted_class_index: int
    target_class_index: int
    predicted_class_label: str | None
    target_class_label: str | None
    confidence: float
    target_probability: float
    predictions: np.ndarray
    layer_name: str
    backbone_name: str | None
    used_pre_softmax: bool
    feature_map_shape: tuple[int, ...]
    gradients_shape: tuple[int, ...]
    weights_shape: tuple[int, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing the Grad-CAM output."""
        return {
            "layer_name": self.layer_name,
            "backbone_name": self.backbone_name,
            "predicted_class_index": self.predicted_class_index,
            "predicted_class_label": self.predicted_class_label,
            "target_class_index": self.target_class_index,
            "target_class_label": self.target_class_label,
            "confidence": round(self.confidence, 6),
            "target_probability": round(self.target_probability, 6),
            "used_pre_softmax": self.used_pre_softmax,
            "feature_map_shape": list(self.feature_map_shape),
            "gradients_shape": list(self.gradients_shape),
            "weights_shape": list(self.weights_shape),
            "heatmap_shape": list(self.heatmap.shape),
            "heatmap_min": round(float(np.min(self.heatmap)), 6),
            "heatmap_max": round(float(np.max(self.heatmap)), 6),
            "heatmap_mean": round(float(np.mean(self.heatmap)), 6),
        }


def load_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> tf.keras.Model:
    """Load the saved Keras model for inference and Grad-CAM."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    return tf.keras.models.load_model(path, compile=False)


def load_class_names(class_names_path: Path | str = DEFAULT_CLASS_NAMES_PATH) -> list[str]:
    """Load the ordered class names list from ``models/class_names.json``."""
    path = Path(class_names_path)
    if not path.is_file():
        raise FileNotFoundError(f"Class names file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data or not all(isinstance(x, str) and x.strip() for x in data):
        raise ValueError(f"Class names file must contain a non-empty list of strings: {path}")
    return [item.strip() for item in data]


def _get_output_rank(layer: tf.keras.layers.Layer) -> int | None:
    """Safely determine the rank of a layer's output tensor, if known."""
    try:
        shape = layer.output.shape
    except (AttributeError, ValueError):
        return None
    if shape is None:
        return None
    return len(shape)


def _is_4d_conv_layer(layer: tf.keras.layers.Layer) -> bool:
    """Return True if ``layer`` is a 2D convolutional layer outputting a 4D tensor."""
    return isinstance(layer, CONV_LAYER_TYPES) and _get_output_rank(layer) == 4


def _infer_target_size(model: tf.keras.Model) -> tuple[int, int]:
    """Infer ``(height, width)`` input spatial size from a Keras model."""
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if (
        isinstance(input_shape, tuple)
        and len(input_shape) == 4
        and isinstance(input_shape[1], int)
        and isinstance(input_shape[2], int)
    ):
        return (input_shape[1], input_shape[2])
    return DEFAULT_IMG_SIZE


def find_last_conv_layer(
    model: tf.keras.Model,
    *,
    preferred_backbone: str | None = None,
) -> tuple[str, str | None]:
    """Locate the final 2D convolutional layer in a flat or nested Keras model.

    Returns ``(layer_name, backbone_name)`` where ``backbone_name`` is ``None``
    if the convolutional layer lives directly in ``model``.

    For ``FreshVision_EfficientNetB0``, this returns
    ``("top_conv", "efficientnetb0")``.
    """
    if not isinstance(model, tf.keras.Model):
        raise TypeError(f"Expected a tf.keras.Model instance, got {type(model).__name__}.")

    if preferred_backbone is not None:
        try:
            backbone = model.get_layer(preferred_backbone)
        except ValueError as exc:
            raise ValueError(
                f"Backbone layer {preferred_backbone!r} not found in model {model.name!r}."
            ) from exc
        if not isinstance(backbone, tf.keras.Model):
            raise ValueError(
                f"Backbone layer {preferred_backbone!r} is not a nested Keras Model."
            )
        for layer in reversed(backbone.layers):
            if _is_4d_conv_layer(layer):
                return layer.name, backbone.name
        raise ValueError(
            f"No 2D convolutional layer with 4D output found in backbone {preferred_backbone!r}."
        )

    # Traverse top-level layers in reverse so we select the deepest/final conv layer.
    for layer in reversed(model.layers):
        if _is_4d_conv_layer(layer):
            return layer.name, None
        if isinstance(layer, tf.keras.Model):
            for inner_layer in reversed(layer.layers):
                if _is_4d_conv_layer(inner_layer):
                    return inner_layer.name, layer.name

    raise ValueError(
        f"Could not find a 2D convolutional layer with 4D output in model {model.name!r}."
    )


def _locate_layer(
    model: tf.keras.Model,
    layer_name: str,
    backbone_name: str | None = None,
) -> tuple[tf.keras.layers.Layer, str | None]:
    """Find ``layer_name`` inside ``model`` or its nested backbone sub-model."""
    if not isinstance(layer_name, str) or not layer_name.strip():
        raise ValueError("layer_name must be a non-empty string.")
    target_name = layer_name.strip()

    if backbone_name is not None:
        try:
            backbone = model.get_layer(backbone_name)
        except ValueError as exc:
            raise ValueError(
                f"Backbone layer {backbone_name!r} not found in model {model.name!r}."
            ) from exc
        if not isinstance(backbone, tf.keras.Model):
            raise ValueError(f"Layer {backbone_name!r} is not a nested Keras Model.")
        try:
            layer = backbone.get_layer(target_name)
        except ValueError as exc:
            raise ValueError(
                f"Layer {target_name!r} not found in backbone {backbone_name!r}."
            ) from exc
        return layer, backbone.name

    # Check top-level model first.
    for layer in model.layers:
        if layer.name == target_name:
            return layer, None

    # Then inspect nested Functional/Sequential sub-models.
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            for inner_layer in layer.layers:
                if inner_layer.name == target_name:
                    return inner_layer, layer.name

    raise ValueError(
        f"Target layer {target_name!r} was not found in model {model.name!r} "
        "or its nested sub-models."
    )


def preprocess_image_input(
    image_input: str | Path | Image.Image | np.ndarray | tf.Tensor,
    target_size: tuple[int, int] = DEFAULT_IMG_SIZE,
) -> np.ndarray:
    """Validate and convert an image input to a ``(1, H, W, 3)`` float32 batch.

    Notes:
        - File paths and ``PIL.Image.Image`` objects are converted to RGB and
          resized to ``(width, height) = (target_size[1], target_size[0])``
          using Lanczos resampling.
        - Raw arrays/tensors must have shape ``(H, W, 3)`` or ``(1, H, W, 3)``.
          If spatial dimensions differ from ``target_size``, they are resized
          using bilinear interpolation.
        - Pixel values remain in ``[0.0, 255.0]`` float32 because Keras
          ``EfficientNetB0`` applies built-in ``rescaling`` and
          ``normalization`` layers inside the backbone.
    """
    if len(target_size) != 2 or target_size[0] <= 0 or target_size[1] <= 0:
        raise ValueError(f"target_size must be a pair of positive integers, got {target_size!r}.")
    target_h, target_w = int(target_size[0]), int(target_size[1])

    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        try:
            with Image.open(path) as img:
                rgb = img.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
                arr = np.asarray(rgb, dtype=np.float32)
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Could not read image file {path}: {exc}") from exc
        batch = np.expand_dims(arr, axis=0)
    elif isinstance(image_input, Image.Image):
        rgb = image_input.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
        arr = np.asarray(rgb, dtype=np.float32)
        batch = np.expand_dims(arr, axis=0)
    elif isinstance(image_input, (np.ndarray, tf.Tensor)):
        raw = image_input.numpy() if isinstance(image_input, tf.Tensor) else np.asarray(image_input)
        if raw.dtype == np.bool_:
            raise ValueError("Image array must contain numeric pixel values, not booleans.")
        if raw.ndim == 3:
            batch = raw[np.newaxis, ...].astype(np.float32, copy=False)
        elif raw.ndim == 4 and raw.shape[0] == 1:
            batch = raw.astype(np.float32, copy=False)
        else:
            raise ValueError(
                "Expected image shape (H, W, 3) or (1, H, W, 3), "
                f"got {raw.shape}."
            )
        if batch.shape[-1] != 3:
            raise ValueError(
                f"Expected 3 RGB color channels in last axis, got {batch.shape[-1]}."
            )
        if batch.shape[1] == 0 or batch.shape[2] == 0:
            raise ValueError(f"Image dimensions must be non-empty, got shape {batch.shape}.")
        if not np.all(np.isfinite(batch)):
            raise ValueError("Image array contains NaN or infinite pixel values.")
        if batch.shape[1] != target_h or batch.shape[2] != target_w:
            batch = tf.image.resize(batch, (target_h, target_w), method="bilinear").numpy()
    else:
        raise TypeError(
            "image_input must be a file path, PIL.Image.Image, numpy.ndarray, "
            f"or tf.Tensor; got {type(image_input).__name__}."
        )

    if not np.all(np.isfinite(batch)):
        raise ValueError("Preprocessed image batch contains NaN or infinite values.")
    return batch.astype(np.float32, copy=False)


def compute_gradcam_heatmap(
    conv_outputs: tf.Tensor | np.ndarray,
    grads: tf.Tensor | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute channel-wise weights and normalized Grad-CAM heatmap in ``[0, 1]``.

    Args:
        conv_outputs: Feature maps tensor/array of shape ``(1, H, W, C)``.
        grads: Gradients of target class score w.r.t. ``conv_outputs``,
            matching shape ``(1, H, W, C)``.

    Returns:
        ``(heatmap, channel_weights)`` where:
        - ``heatmap`` is a 2D ``float32`` NumPy array of shape ``(H, W)``
          normalized to ``[0.0, 1.0]`` (all zeros if all activations are <= 0).
        - ``channel_weights`` is a 1D ``float32`` NumPy array of shape ``(C,)``.
    """
    conv_tensor = tf.convert_to_tensor(conv_outputs, dtype=tf.float32)
    grad_tensor = tf.convert_to_tensor(grads, dtype=tf.float32)

    if conv_tensor.ndim != 4 or conv_tensor.shape[0] != 1:
        raise ValueError(
            f"Expected conv_outputs of shape (1, H, W, C), got {tuple(conv_tensor.shape)}."
        )
    if grad_tensor.shape != conv_tensor.shape:
        raise ValueError(
            f"grads shape {tuple(grad_tensor.shape)} must match "
            f"conv_outputs shape {tuple(conv_tensor.shape)}."
        )
    if not bool(tf.reduce_all(tf.math.is_finite(conv_tensor))):
        raise ValueError("conv_outputs contains NaN or infinite values.")
    if not bool(tf.reduce_all(tf.math.is_finite(grad_tensor))):
        raise ValueError("Gradients contain NaN or infinite values.")

    # Step 5a: Global-average-pool gradients over batch & spatial axes -> (C,)
    channel_weights = tf.reduce_mean(grad_tensor, axis=(0, 1, 2))

    # Step 5b: Weighted combination of feature maps across channels -> (H, W)
    feature_map = conv_tensor[0]
    heatmap = tf.reduce_sum(feature_map * channel_weights, axis=-1)

    # Keep only features with positive influence on the target class score.
    heatmap = tf.maximum(heatmap, 0.0)

    # Step 6: Normalize safely to [0.0, 1.0] without producing NaN for zero maps.
    max_val = tf.reduce_max(heatmap)
    heatmap = tf.cond(
        max_val > 0.0,
        lambda: heatmap / max_val,
        lambda: tf.zeros_like(heatmap),
    )

    heatmap_np = np.clip(heatmap.numpy().astype(np.float32, copy=False), 0.0, 1.0)
    weights_np = channel_weights.numpy().astype(np.float32, copy=False)
    return heatmap_np, weights_np


def _is_softmax_dense_layer(layer: tf.keras.layers.Layer) -> bool:
    """Return True if ``layer`` is a Dense layer using softmax activation."""
    if not isinstance(layer, tf.keras.layers.Dense):
        return False
    activation = getattr(layer, "activation", None)
    return activation is tf.keras.activations.softmax or (
        getattr(activation, "__name__", None) == "softmax"
    )


class GradCAM:
    """Grad-CAM explainer using ``tf.GradientTape`` for FreshVision AI models."""

    def __init__(
        self,
        model: tf.keras.Model,
        *,
        layer_name: str | None = None,
        backbone_name: str | None = None,
        class_names: Sequence[str] | None = None,
        use_pre_softmax: bool = True,
    ) -> None:
        if not isinstance(model, tf.keras.Model):
            raise TypeError(f"Expected a tf.keras.Model instance, got {type(model).__name__}.")

        self.model = model
        self.class_names = list(class_names) if class_names is not None else None
        self.use_pre_softmax = bool(use_pre_softmax)
        self.target_size = _infer_target_size(model)

        # Resolve target convolutional layer automatically if not provided.
        if layer_name is None:
            resolved_layer, resolved_backbone = find_last_conv_layer(
                model,
                preferred_backbone=backbone_name,
            )
        else:
            layer_obj, resolved_backbone = _locate_layer(
                model,
                layer_name,
                backbone_name=backbone_name,
            )
            if _get_output_rank(layer_obj) != 4:
                raise ValueError(
                    f"Target layer {layer_name!r} must output a 4D tensor (batch, H, W, C), "
                    f"got shape {getattr(layer_obj.output, 'shape', None)}."
                )
            resolved_layer = layer_obj.name

        self.layer_name = resolved_layer
        self.backbone_name = resolved_backbone

        if self.backbone_name is not None:
            backbone = self.model.get_layer(self.backbone_name)
            backbone_idx = self.model.layers.index(backbone)
            target_layer = backbone.get_layer(self.layer_name)
            # Extract both the target conv activation and the backbone's final
            # output in one forward pass so GradientTape traces through
            # top_bn -> top_activation -> classification head seamlessly.
            self._feature_extractor = tf.keras.Model(
                inputs=backbone.inputs,
                outputs=[target_layer.output, backbone.output],
                name=f"{backbone.name}_gradcam_extractor",
            )
            self._head_layers = self.model.layers[backbone_idx + 1 :]
        else:
            target_layer = self.model.get_layer(self.layer_name)
            self._feature_extractor = tf.keras.Model(
                inputs=self.model.inputs,
                outputs=[target_layer.output, self.model.output],
                name=f"{self.model.name}_gradcam_extractor",
            )
            self._head_layers = []

    def _forward_head(
        self,
        backbone_output: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor, bool]:
        """Run classification head layers, optionally exposing pre-softmax logits."""
        if not self._head_layers:
            return backbone_output, backbone_output, False

        x = backbone_output
        for layer in self._head_layers[:-1]:
            x = layer(x, training=False)

        final_layer = self._head_layers[-1]
        if self.use_pre_softmax and _is_softmax_dense_layer(final_layer):
            logits = tf.matmul(x, final_layer.kernel)
            if final_layer.use_bias:
                logits = logits + final_layer.bias
            probs = tf.nn.softmax(logits, axis=-1)
            return probs, logits, True

        probs = final_layer(x, training=False)
        return probs, probs, False

    def generate(
        self,
        image_input: str | Path | Image.Image | np.ndarray | tf.Tensor,
        *,
        class_index: int | None = None,
    ) -> GradCAMResult:
        """Compute a normalized Grad-CAM heatmap for a single image input.

        Args:
            image_input: Path to an image, ``PIL.Image.Image``, NumPy array, or
                TensorFlow tensor with RGB channels.
            class_index: Optional target class index to explain. If ``None``,
                uses the model's top-1 predicted class index.
        """
        image_batch = preprocess_image_input(image_input, target_size=self.target_size)
        image_tensor = tf.convert_to_tensor(image_batch, dtype=tf.float32)

        with tf.GradientTape() as tape:
            if self.backbone_name is not None:
                conv_outputs, backbone_output = self._feature_extractor(
                    image_tensor,
                    training=False,
                )
                tape.watch(conv_outputs)
                predictions, score_tensor, used_pre_softmax = self._forward_head(
                    backbone_output
                )
            else:
                conv_outputs, predictions = self._feature_extractor(
                    image_tensor,
                    training=False,
                )
                tape.watch(conv_outputs)
                score_tensor = predictions
                used_pre_softmax = False

            probs_np = predictions.numpy()[0].astype(np.float32, copy=False)
            num_classes = int(probs_np.shape[0])
            predicted_idx = int(np.argmax(probs_np))

            if class_index is None:
                target_idx = predicted_idx
            else:
                if isinstance(class_index, bool) or not isinstance(class_index, (int, np.integer)):
                    raise ValueError(f"class_index must be an integer, got {class_index!r}.")
                target_idx = int(class_index)
                if target_idx < 0 or target_idx >= num_classes:
                    raise ValueError(
                        f"class_index ({target_idx}) out of range [0, {num_classes - 1}]."
                    )

            target_score = score_tensor[:, target_idx]

        # Step 4: Gradients of target class score w.r.t. convolutional feature maps.
        grads = tape.gradient(target_score, conv_outputs)
        if grads is None:
            raise RuntimeError(
                f"Gradients returned None for layer {self.layer_name!r}. "
                "Verify that the layer is differentiable and connected to the model output."
            )

        # Steps 5 & 6: Channel weights and normalized [0, 1] heatmap.
        heatmap, channel_weights = compute_gradcam_heatmap(conv_outputs, grads)

        pred_label = (
            self.class_names[predicted_idx]
            if self.class_names is not None and predicted_idx < len(self.class_names)
            else None
        )
        target_label = (
            self.class_names[target_idx]
            if self.class_names is not None and target_idx < len(self.class_names)
            else None
        )

        return GradCAMResult(
            heatmap=heatmap,
            predicted_class_index=predicted_idx,
            target_class_index=target_idx,
            predicted_class_label=pred_label,
            target_class_label=target_label,
            confidence=float(probs_np[predicted_idx]),
            target_probability=float(probs_np[target_idx]),
            predictions=probs_np,
            layer_name=self.layer_name,
            backbone_name=self.backbone_name,
            used_pre_softmax=used_pre_softmax,
            feature_map_shape=tuple(int(d) for d in conv_outputs.shape),
            gradients_shape=tuple(int(d) for d in grads.shape),
            weights_shape=tuple(int(d) for d in channel_weights.shape),
        )


def generate_gradcam(
    model: tf.keras.Model,
    image_input: str | Path | Image.Image | np.ndarray | tf.Tensor,
    *,
    layer_name: str | None = None,
    backbone_name: str | None = None,
    class_index: int | None = None,
    class_names: Sequence[str] | None = None,
    use_pre_softmax: bool = True,
) -> GradCAMResult:
    """Convenience function to compute a Grad-CAM heatmap in one call."""
    explainer = GradCAM(
        model,
        layer_name=layer_name,
        backbone_name=backbone_name,
        class_names=class_names,
        use_pre_softmax=use_pre_softmax,
    )
    return explainer.generate(image_input, class_index=class_index)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FreshVision AI - Grad-CAM using TensorFlow GradientTape (Subtask 3.1.1)"
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to input produce image.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to saved Keras model (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--class-names",
        type=Path,
        default=DEFAULT_CLASS_NAMES_PATH,
        help=f"Path to class_names.json (default: {DEFAULT_CLASS_NAMES_PATH}).",
    )
    parser.add_argument(
        "--layer-name",
        type=str,
        default=None,
        help="Optional target conv layer name (auto-detected if omitted).",
    )
    parser.add_argument(
        "--class-index",
        type=int,
        default=None,
        help="Optional target class index (defaults to predicted top-1 class).",
    )
    parser.add_argument(
        "--post-softmax",
        action="store_true",
        help="Differentiate post-softmax probability instead of pre-softmax logit.",
    )
    parser.add_argument(
        "--save-heatmap",
        type=Path,
        default=None,
        help="Optional .npy file path to save the normalized Grad-CAM heatmap.",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional .json file path to save Grad-CAM summary metadata.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        model = load_model(args.model)
        class_names = load_class_names(args.class_names) if args.class_names.is_file() else None
        result = generate_gradcam(
            model,
            args.image,
            layer_name=args.layer_name,
            class_index=args.class_index,
            class_names=class_names,
            use_pre_softmax=not args.post_softmax,
        )
    except (FileNotFoundError, ValueError, RuntimeError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    summary = result.to_summary_dict()
    print(json.dumps(summary, indent=2))

    if args.save_heatmap is not None:
        args.save_heatmap.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_heatmap, result.heatmap)

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
