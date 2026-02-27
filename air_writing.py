"""
air_writing.py
──────────────
Real-time air-writing recognition.

- Tracks index-finger tip (MediaPipe landmark 8).
- Draws the trajectory on a blank canvas.
- After a pause the canvas is fed into the trained CNN.
- The recognised letter is displayed on the webcam frame.

Usage:
    python air_writing.py

Controls:
    SPACE  → clear canvas / start new letter
    ESC    → quit
"""

import time
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

from config import (STROKE_MODEL_PATH, HAND_LANDMARKER_PATH, CLASSES,
                    AIR_CANVAS_SIZE, AIR_TRAIL_THICKNESS,
                    AIR_IMG_SIZE, MAX_TRAIL_POINTS,
                    MIN_DETECTION_CONF, MIN_TRACKING_CONF)
from preprocess import preprocess_canvas


# ─── Hand connections for drawing ─────────────────────────────────────────────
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
        cv2.circle(frame, pt, 3, (0, 255, 0), -1)


# ─── Constants ────────────────────────────────────────────────────────────────
PAUSE_THRESHOLD_SEC = 1.5   # seconds without movement → trigger recognition
MIN_POINTS_TO_PRED  = 10    # minimum trail points before attempting prediction
PINCH_THRESHOLD     = 0.06  # normalised distance (0-1) to activate the pen


def run_air_writing():
    # Load stroke model (trained on synthetic air-writing strokes)
    if not tf.io.gfile.exists(STROKE_MODEL_PATH):
        print(f"[ERROR] No stroke model found at {STROKE_MODEL_PATH}.")
        print("Run these steps first:")
        print("  1. python generate_stroke_data.py")
        print("  2. python train_stroke_cnn.py")
        return

    model = tf.keras.models.load_model(STROKE_MODEL_PATH)
    print("Model loaded.")

    BaseOptions        = mp.tasks.BaseOptions
    HandLandmarker     = mp.tasks.vision.HandLandmarker
    HandLandmarkerOpts = mp.tasks.vision.HandLandmarkerOptions
    RunningMode        = mp.tasks.vision.RunningMode
    landmarker_options = HandLandmarkerOpts(
        base_options=BaseOptions(model_asset_path=HAND_LANDMARKER_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=MIN_DETECTION_CONF,
        min_hand_presence_confidence=MIN_DETECTION_CONF,
        min_tracking_confidence=MIN_TRACKING_CONF,
    )

    cap = cv2.VideoCapture(0)

    canvas  = np.zeros((AIR_CANVAS_SIZE, AIR_CANVAS_SIZE), dtype=np.uint8)
    points  = []           # (x, y) trail
    last_pt = None
    last_move_time = time.time()

    recognised     = ""
    recognised_buf = []    # list of recognised letters this session
    predicted_once = False  # lock: only predict once per stroke

    prev_frame_time = time.time()
    fps             = 0

    print("Air writing started. Use your index finger to write letters.")
    print("SPACE → clear | ESC → quit")

    with HandLandmarker.create_from_options(landmarker_options) as landmarker:
      while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)   # mirror
        h, w  = frame.shape[:2]

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms    = int(time.time() * 1000)
        result   = landmarker.detect_for_video(mp_image, ts_ms)

        finger_detected = False

        if result.hand_landmarks:
            for hand_lms in result.hand_landmarks:
                draw_hand(frame, hand_lms, h, w)

                # Index fingertip = landmark 8, Thumb tip = landmark 4
                lm8 = hand_lms[8]
                lm4 = hand_lms[4]
                px  = int(lm8.x * w)
                py  = int(lm8.y * h)

                # Pinch = thumb tip close to index tip (normalised distance)
                pinch_dist = np.hypot(lm4.x - lm8.x, lm4.y - lm8.y)
                pen_active = pinch_dist < PINCH_THRESHOLD

                # Visual indicator: green circle = drawing, red = pen lifted
                dot_color = (0, 255, 0) if pen_active else (0, 0, 255)
                cv2.circle(frame, (px, py), 10, dot_color, -1)
                label = "PEN ON" if pen_active else "PEN OFF"
                cv2.putText(frame, label, (px + 14, py + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, dot_color, 2)

                # Map camera coords → canvas coords
                cx = int(lm8.x * AIR_CANVAS_SIZE)
                cy = int(lm8.y * AIR_CANVAS_SIZE)

                if pen_active:
                    if last_pt is not None:
                        dist = np.hypot(cx - last_pt[0], cy - last_pt[1])
                        if dist > 3:
                            points.append((cx, cy))
                            if len(points) > MAX_TRAIL_POINTS:
                                points.pop(0)
                            cv2.line(canvas, last_pt, (cx, cy),
                                     255, AIR_TRAIL_THICKNESS)
                            last_move_time = time.time()
                            predicted_once = False  # new movement -> unlock
                    else:
                        points.append((cx, cy))
                    last_pt = (cx, cy)
                else:
                    # Pen lifted — break the stroke so lines don't span gaps
                    last_pt = None

                finger_detected = True

        if not finger_detected:
            last_pt = None

        # ── Auto-recognise after pause ──
        idle = time.time() - last_move_time
        if (idle > PAUSE_THRESHOLD_SEC
                and len(points) >= MIN_POINTS_TO_PRED
                and not predicted_once):
            inp  = preprocess_canvas(canvas, size=AIR_IMG_SIZE)
            prob = model.predict(inp, verbose=0)[0]
            idx  = int(np.argmax(prob))
            conf = float(prob[idx])

            recognised = f"{CLASSES[idx].upper()} ({conf:.0%})"
            recognised_buf.append(CLASSES[idx].upper())
            predicted_once = True  # lock until next movement

            print(f"Recognised: {recognised}")

            # Clear canvas / reset
            canvas     = np.zeros((AIR_CANVAS_SIZE, AIR_CANVAS_SIZE), dtype=np.uint8)
            points     = []
            last_pt    = None
            last_move_time = time.time()

        # ── FPS ──
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_frame_time, 1e-6))
        prev_frame_time = now

        # ── Overlay on frame ──
        word_so_far = "".join(recognised_buf[-20:])

        cv2.rectangle(frame, (0, 0), (w, 55), (30, 30, 30), -1)
        cv2.putText(frame, f"Letter: {recognised}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Word: {word_so_far}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}",
                    (w - 110, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Draw mini canvas preview (top-right corner)
        preview = cv2.resize(canvas, (150, 150))
        preview_bgr = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
        frame[60:210, w - 160:w - 10] = preview_bgr

        # Draw idle progress bar
        bar_filled = min(int((idle / PAUSE_THRESHOLD_SEC) * (w - 20)), w - 20)
        cv2.rectangle(frame, (10, h - 20), (w - 10, h - 10), (50, 50, 50), -1)
        cv2.rectangle(frame, (10, h - 20), (10 + bar_filled, h - 10),
                      (0, 255, 100), -1)

        cv2.imshow("Air Writing", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:          # ESC
            break
        elif key == ord(" "): # SPACE → clear
            canvas         = np.zeros((AIR_CANVAS_SIZE, AIR_CANVAS_SIZE), dtype=np.uint8)
            points         = []
            last_pt        = None
            recognised     = ""
            recognised_buf = []
            last_move_time = time.time()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_air_writing()
