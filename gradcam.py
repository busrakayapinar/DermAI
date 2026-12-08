"""Grad-CAM explainability module for skin lesion classification.

Generates a class activation heatmap highlighting the exact skin region
(cyst, periorbital plaque, erythema, or pigmented border) driving the model's
prediction, and overlays it onto the original RGB image.
"""

from __future__ import annotations

from typing import Optional
import cv2
import numpy as np
import tensorflow as tf


def _find_last_conv_layer_name(layer_container: tf.keras.Model) -> str:
    """Locate the last convolutional or activation feature-map layer."""
    preferred_names = ("top_conv", "Conv_1", "out_relu", "block_16_project_BN")
    layer_names = {layer.name for layer in layer_container.layers}
    for name in preferred_names:
        if name in layer_names:
            return name

    for layer in reversed(layer_container.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
            return layer.name
        try:
            shape = layer.output.shape
            if len(shape) == 4:
                return layer.name
        except Exception:
            continue
    raise ValueError("Could not find a 4D convolutional layer for Grad-CAM.")


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    model_input: np.ndarray,
    class_index: Optional[int] = None,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Compute a normalized [0, 1] Grad-CAM heatmap for the given model and input.

    Supports both flat Keras Models and Models containing a nested Transfer Learning
    backbone (e.g., MobileNetV2 or EfficientNetB0).

    Returns:
        heatmap: (H, W) float32 array normalized to [0, 1]
        target_index: integer class index explained
        probs: (num_classes,) float32 predicted probability vector
    """
    input_tensor = tf.convert_to_tensor(model_input, dtype=tf.float32)

    # Identify if the model contains a nested backbone (Functional/Model layer)
    backbone_idx = None
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model) and len(layer.layers) > 5:
            backbone_idx = idx
            break

    if backbone_idx is not None:
        pre_layers = model.layers[:backbone_idx]
        backbone: tf.keras.Model = model.layers[backbone_idx]
        post_layers = model.layers[backbone_idx + 1 :]

        last_conv_name = _find_last_conv_layer_name(backbone)
        backbone_probe = tf.keras.Model(
            inputs=backbone.inputs,
            outputs=[backbone.get_layer(last_conv_name).output, backbone.output],
        )

        x = input_tensor
        for layer in pre_layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            x = layer(x, training=False)

        with tf.GradientTape() as tape:
            conv_outputs, backbone_out = backbone_probe(x, training=False)
            tape.watch(conv_outputs)
            y = backbone_out
            for layer in post_layers:
                y = layer(y, training=False)
            preds = y
            probs = preds[0].numpy()
            target_index = int(np.argmax(probs)) if class_index is None else int(class_index)
            class_score = preds[:, target_index]
    else:
        last_conv_name = _find_last_conv_layer_name(model)
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_name).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(input_tensor, training=False)
            tape.watch(conv_outputs)
            probs = preds[0].numpy()
            target_index = int(np.argmax(probs)) if class_index is None else int(class_index)
            class_score = preds[:, target_index]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        # Fallback uniform map if gradients vanish completely
        h, w = model_input.shape[1], model_input.shape[2]
        return np.zeros((h, w), dtype=np.float32), target_index, probs

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)

    max_val = tf.reduce_max(heatmap)
    if max_val > 1e-8:
        heatmap = heatmap / max_val

    heatmap_np = heatmap.numpy().astype(np.float32)
    return heatmap_np, target_index, probs


def overlay_gradcam(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.42,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Resize Grad-CAM heatmap and blend it onto the original RGB image."""
    if original_rgb.dtype != np.uint8:
        base_img = np.clip(original_rgb, 0, 255).astype(np.uint8)
    else:
        base_img = original_rgb.copy()

    height, width = base_img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_CUBIC)
    heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)

    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(base_img, 1.0 - alpha, colored_rgb, alpha, 0)
    return overlay
