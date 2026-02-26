"""
real_time.py
Real-time ASL gesture recognition via webcam.

Modes:
    python real_time.py              # CNN (default)
    python real_time.py --mode svm   # SVM landmarks

Controls:
    ESC  -> quit
    S    -> save frame to results/
"""

import argparse
import os
import pickle
import time
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

from config import (CNN_MODEL_PATH, LANDMARK_MODEL_PATH, HAND_LANDMARKER_PATH,
                    CLASSES, MIN_DETECTION_CONF, MIN_TRACKING_CONF, RESULTS_DIR)
from preprocess import frame_to_model_input


HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17),
]


def draw_hand(frame, landmarks, h, w):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 200, 255), 1)
    for pt in pts:
        cv2.circle(frame, pt, 4, (0, 255, 0), -1)


class PredictionBuffer:
    def __init__(self, n=10):
        self._buf = []
        self._n   = n

    def push(self, label):
        self._buf.append(label)
        if len(self._buf) > self._n:
            self._buf.pop(0)
        return max(set(self._buf), key=self._buf.count)


def landmarks_to_features(hand_landmarks):
    coords = np.array([[lm.x, lm.y] for lm in hand_landmarks], dtype=np.float32)
    coords -= coords[0]
    scale   = np.max(np.abs(coords)) + 1e-6
    coords /= scale
    return coords.flatten()


def make_video_landmarker():
    BaseOptions        = mp.tasks.BaseOptions
    HandLandmarker     = mp.tasks.vision.HandLandmarker
    HandLandmarkerOpts = mp.tasks.vision.HandLandmarkerOptions
    RunningMode        = mp.tasks.vision.RunningMode
    return HandLandmarker.create_from_options(HandLandmarkerOpts(
        base_options=BaseOptions(model_asset_path=HAND_LANDMARKER_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=MIN_DETECTION_CONF,
        min_hand_presence_confidence=MIN_DETECTION_CONF,
        min_tracking_confidence=MIN_TRACKING_CONF,
    ))


def run_cnn_mode():
    if not tf.io.gfile.exists(CNN_MODEL_PATH):
        print(f"[ERROR] Model not found: {CNN_MODEL_PATH}")
        print("Train first:  python train_cnn.py")
        return

    model = tf.keras.models.load_model(CNN_MODEL_PATH)
    print("CNN model loaded.")

    cap       = cv2.VideoCapture(0)
    buf       = PredictionBuffer(n=8)
    prev_t    = time.time()
    fps       = 0.0
    latencies = []

    print("CNN real-time started. ESC to quit | S to save frame.")

    with make_video_landmarker() as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms    = int(time.time() * 1000)
            result   = landmarker.detect_for_video(mp_image, ts_ms)

            label = "-"
            conf  = 0.0

            if result.hand_landmarks:
                for hand_lms in result.hand_landmarks:
                    draw_hand(frame, hand_lms, h, w)

                    xs = [lm.x for lm in hand_lms]
                    ys = [lm.y for lm in hand_lms]
                    margin = 0.05
                    x1 = max(0, int((min(xs) - margin) * w))
                    y1 = max(0, int((min(ys) - margin) * h))
                    x2 = min(w, int((max(xs) + margin) * w))
                    y2 = min(h, int((max(ys) + margin) * h))

                    roi = frame[y1:y2, x1:x2]
                    if roi.size == 0:
                        continue

                    t0   = time.perf_counter()
                    inp  = frame_to_model_input(roi)
                    prob = model.predict(inp, verbose=0)[0]
                    lat  = (time.perf_counter() - t0) * 1000
                    latencies.append(lat)

                    idx   = int(np.argmax(prob))
                    conf  = float(prob[idx])
                    label = buf.push(CLASSES[idx].upper())

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{label} {conf:.0%}",
                                (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            now     = time.time()
            fps     = 0.9 * fps + 0.1 / max(now - prev_t, 1e-6)
            prev_t  = now
            avg_lat = np.mean(latencies[-30:]) if latencies else 0.0

            cv2.rectangle(frame, (0, 0), (w, 40), (20, 20, 20), -1)
            cv2.putText(frame, f"Gesture: {label}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 100), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}  Lat: {avg_lat:.1f}ms",
                        (w - 260, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Gesture Recognition - CNN", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif key == ord("s"):
                path = os.path.join(RESULTS_DIR, f"capture_{int(time.time())}.png")
                cv2.imwrite(path, frame)
                print(f"Saved: {path}")

    cap.release()
    cv2.destroyAllWindows()

    if latencies:
        print(f"\nMean inference latency: {np.mean(latencies):.2f} ms")
        print(f"Max: {np.max(latencies):.2f} ms | Min: {np.min(latencies):.2f} ms")


def run_svm_mode():
    if not os.path.exists(LANDMARK_MODEL_PATH):
        print(f"[ERROR] SVM model not found: {LANDMARK_MODEL_PATH}")
        print("Train first:  python train_landmark.py")
        return

    with open(LANDMARK_MODEL_PATH, "rb") as f:
        saved = pickle.load(f)
    clf = saved["model"]
    le  = saved["encoder"]
    print("SVM model loaded.")

    cap       = cv2.VideoCapture(0)
    buf       = PredictionBuffer(n=8)
    prev_t    = time.time()
    fps       = 0.0
    latencies = []

    print("SVM real-time started. ESC to quit.")

    with make_video_landmarker() as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms    = int(time.time() * 1000)
            result   = landmarker.detect_for_video(mp_image, ts_ms)

            label = "-"

            if result.hand_landmarks:
                for hand_lms in result.hand_landmarks:
                    draw_hand(frame, hand_lms, h, w)
                    features = landmarks_to_features(hand_lms)

                    t0   = time.perf_counter()
                    pred = clf.predict([features])[0]
                    lat  = (time.perf_counter() - t0) * 1000
                    latencies.append(lat)

                    label = buf.push(le.inverse_transform([pred])[0].upper())

                    wx = int(hand_lms[0].x * w)
                    wy = max(int(hand_lms[0].y * h) - 20, 30)
                    cv2.putText(frame, label, (wx, wy),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 3)

            now    = time.time()
            fps    = 0.9 * fps + 0.1 / max(now - prev_t, 1e-6)
            prev_t = now

            cv2.rectangle(frame, (0, 0), (w, 40), (20, 20, 20), -1)
            cv2.putText(frame, f"Gesture: {label}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 100), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}",
                        (w - 110, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Gesture Recognition - SVM", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

    if latencies:
        print(f"\nMean SVM latency: {np.mean(latencies):.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cnn", "svm"], default="cnn")
    args = parser.parse_args()

    if args.mode == "svm":
        run_svm_mode()
    else:
        run_cnn_mode()
