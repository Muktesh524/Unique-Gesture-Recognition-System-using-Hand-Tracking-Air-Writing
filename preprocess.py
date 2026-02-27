"""
preprocess.py
─────────────
Image preprocessing utilities used by both training and inference pipelines.
"""

import cv2
import numpy as np
from config import IMG_SIZE


def load_and_preprocess(image_path: str, size: int = IMG_SIZE) -> np.ndarray:
    """
    Load an image from disk, convert to grayscale, denoise, and resize.
    Returns a float32 array of shape (size, size, 1) normalised to [0, 1].
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    resized = cv2.resize(binary, (size, size))
    normalised = resized.astype(np.float32) / 255.0
    return normalised[..., np.newaxis]   # (H, W, 1)


def frame_to_model_input(frame: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """
    Convert a raw BGR webcam frame (or ROI) to a model-ready tensor.
    Returns shape (1, size, size, 1).
    """
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    resized    = cv2.resize(binary, (size, size))
    normalised = resized.astype(np.float32) / 255.0
    return normalised[np.newaxis, ..., np.newaxis]   # (1, H, W, 1)


def preprocess_canvas(canvas: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """
    Prepare an air-writing canvas (grayscale) for CNN inference.
    Applies the same blur + Otsu pipeline used during training.
    Returns shape (1, size, size, 1).
    """
    if canvas.ndim == 3:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    blurred    = cv2.GaussianBlur(canvas, (3, 3), 0)
    _, binary  = cv2.threshold(blurred, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    resized    = cv2.resize(binary, (size, size))
    normalised = resized.astype(np.float32) / 255.0
    return normalised[np.newaxis, ..., np.newaxis]
