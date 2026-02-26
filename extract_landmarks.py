"""
extract_landmarks.py
────────────────────
Use MediaPipe to extract 21-landmark features from every image in the
ASL dataset and save them as a CSV file ready for SVM / MLP training.

Usage:
    python extract_landmarks.py
"""

import os
import csv
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

from config import DATA_DIR, RESULTS_DIR, CLASSES, NUM_LANDMARKS, HAND_LANDMARKER_PATH


# ─── Build landmarker once (reused for every image) ───────────────────────────
def _make_static_landmarker():
    BaseOptions         = mp.tasks.BaseOptions
    HandLandmarker      = mp.tasks.vision.HandLandmarker
    HandLandmarkerOpts  = mp.tasks.vision.HandLandmarkerOptions
    RunningMode         = mp.tasks.vision.RunningMode

    options = HandLandmarkerOpts(
        base_options=BaseOptions(model_asset_path=HAND_LANDMARKER_PATH),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    return HandLandmarker.create_from_options(options)


def extract_landmarks_from_image(image_path: str,
                                  landmarker=None) -> np.ndarray | None:
    """
    Run MediaPipe HandLandmarker on a single image.
    Returns a flat float32 array of length 42 (21 landmarks × x,y),
    normalised relative to the wrist (landmark 0), or None if no hand found.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    rgb      = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    if landmarker is not None:
        result = landmarker.detect(mp_image)
    else:
        with _make_static_landmarker() as _lm:
            result = _lm.detect(mp_image)

    if not result.hand_landmarks:
        return None

    landmarks = result.hand_landmarks[0]   # list of NormalizedLandmark
    coords = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)

    # Wrist-centre normalisation
    coords -= coords[0]

    # Scale normalisation (max extent = 1)
    scale = np.max(np.abs(coords)) + 1e-6
    coords /= scale

    return coords.flatten()   # shape (42,)


def build_landmark_csv(output_csv: str | None = None) -> str:
    """
    Iterate over every class folder in DATA_DIR, extract landmarks from each
    image, and write them to a CSV file.

    Returns the path of the generated CSV.
    """
    if output_csv is None:
        output_csv = os.path.join(RESULTS_DIR, "landmark_features.csv")

    header = [f"lm_{i}" for i in range(NUM_LANDMARKS * 2)] + ["label"]

    rows_written = 0
    rows_skipped = 0

    # Create one landmarker instance for all images (much faster)
    with _make_static_landmarker() as landmarker:
        with open(output_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

            for label in tqdm(CLASSES, desc="Extracting landmarks"):
                class_dir = os.path.join(DATA_DIR, label)
                if not os.path.isdir(class_dir):
                    continue

                for fname in os.listdir(class_dir):
                    if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                        continue
                    img_path = os.path.join(class_dir, fname)
                    features = extract_landmarks_from_image(img_path, landmarker)

                    if features is None:
                        rows_skipped += 1
                        continue

                    writer.writerow(list(features) + [label])
                    rows_written += 1

    print(f"\nDone. Written: {rows_written} | Skipped (no hand detected): {rows_skipped}")
    print(f"CSV saved → {output_csv}")
    return output_csv


if __name__ == "__main__":
    build_landmark_csv()
