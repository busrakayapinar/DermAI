"""Image preprocessing pipeline for dermatological lesion analysis.

Applies:
1. Resize to 224x224
2. Hair & shadow artifact suppression via BlackHat morphology + Telea Inpainting
3. Gaussian Blur denoising
4. LAB color-space CLAHE contrast enhancement to sharpen lesion/cyst borders

Returns both the model-ready tensor and the RGB processed image for UI display.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union
import cv2
import numpy as np
from PIL import Image

TARGET_SIZE: tuple[int, int] = (224, 224)


def load_image_as_rgb(image_source: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
    """Load a path, PIL Image, or numpy array into an RGB uint8 numpy array."""
    if isinstance(image_source, (str, Path)):
        pil_img = Image.open(image_source).convert("RGB")
        return np.asarray(pil_img, dtype=np.uint8)
    if isinstance(image_source, Image.Image):
        return np.asarray(image_source.convert("RGB"), dtype=np.uint8)
    if isinstance(image_source, np.ndarray):
        arr = image_source.copy()
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr
    raise TypeError(f"Unsupported image source type: {type(image_source)}")


def apply_hair_shadow_removal(
    rgb_image: np.ndarray,
    kernel_size: tuple[int, int] = (9, 9),
    threshold_val: int = 12,
    inpaint_radius: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce facial/skin hair and thin shadow artifacts using BlackHat + Inpainting."""
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    _, mask = cv2.threshold(blackhat, threshold_val, 255, cv2.THRESH_BINARY)
    # Slightly dilate mask to cover hair edges cleanly without eroding lesions.
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.dilate(mask, dilate_kernel, iterations=1)

    # Guard against over-inpainting if an entire dark mole triggers a huge mask.
    mask_ratio = float(np.count_nonzero(mask)) / float(mask.size)
    if mask_ratio > 0.25:
        # Restrict mask strictly to narrow/linear high-response hair strokes.
        _, mask = cv2.threshold(blackhat, max(threshold_val + 18, 30), 255, cv2.THRESH_BINARY)

    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    inpainted_bgr = cv2.inpaint(bgr, mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)
    inpainted_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
    return inpainted_rgb, mask


def apply_lab_clahe(
    rgb_image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance lesion/cyst contrast in LAB color space using CLAHE on L channel."""
    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    merged_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    enhanced_rgb = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)
    return enhanced_rgb


def preprocess_image(
    image_source: Union[str, Path, Image.Image, np.ndarray],
    target_size: tuple[int, int] = TARGET_SIZE,
    clahe_clip_limit: float = 2.0,
) -> dict[str, np.ndarray]:
    """Run full preprocessing pipeline and return both display and model arrays.

    Returns a dictionary containing:
        - original_resized: (224, 224, 3) uint8 RGB image
        - preprocessed_rgb: (224, 224, 3) uint8 RGB image after BlackHat+Inpaint,
          Gaussian Blur, and LAB CLAHE (for Streamlit UI visualization)
        - model_input: (1, 224, 224, 3) float32 array in [0, 255] range
        - hair_mask: (224, 224) uint8 binary mask from BlackHat morphology
    """
    rgb_raw = load_image_as_rgb(image_source)
    original_resized = cv2.resize(rgb_raw, target_size, interpolation=cv2.INTER_AREA)

    # 1. Morphological BlackHat + Inpainting (hair & shadow artifact removal)
    inpainted_rgb, hair_mask = apply_hair_shadow_removal(original_resized)

    # 2. Gaussian Blur for sensor/texture noise suppression
    denoised_rgb = cv2.GaussianBlur(inpainted_rgb, (3, 3), sigmaX=0)

    # 3. LAB color space CLAHE contrast enhancement
    preprocessed_rgb = apply_lab_clahe(denoised_rgb, clip_limit=clahe_clip_limit)

    # Model expects float32 [0, 255] (normalization layer lives inside the Keras model)
    model_input = np.expand_dims(preprocessed_rgb.astype(np.float32), axis=0)

    return {
        "original_resized": original_resized,
        "preprocessed_rgb": preprocessed_rgb,
        "model_input": model_input,
        "hair_mask": hair_mask,
    }
