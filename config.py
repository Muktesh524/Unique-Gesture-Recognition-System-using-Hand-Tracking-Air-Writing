import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data", "asl_dataset")
STROKE_DATA_DIR = os.path.join(BASE_DIR, "data", "stroke_dataset")
MODEL_DIR       = os.path.join(BASE_DIR, "models")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")

CNN_MODEL_PATH       = os.path.join(MODEL_DIR, "cnn_gesture.keras")
STROKE_MODEL_PATH    = os.path.join(MODEL_DIR, "stroke_cnn.keras")
LANDMARK_MODEL_PATH  = os.path.join(MODEL_DIR, "landmark_svm.pkl")
HAND_LANDMARKER_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")

os.makedirs(MODEL_DIR,       exist_ok=True)
os.makedirs(RESULTS_DIR,     exist_ok=True)
os.makedirs(STROKE_DATA_DIR, exist_ok=True)

# ─── Image / training ─────────────────────────────────────────────────────────
IMG_SIZE   = 64
BATCH_SIZE = 32
EPOCHS     = 30          # used by train_cnn.py / train_landmark.py
VAL_SPLIT  = 0.2
TEST_SPLIT = 0.1

# ─── Stroke CNN ───────────────────────────────────────────────────────────────
STROKE_EPOCHS            = 40
STROKE_SAMPLES_PER_CLASS = 500

# ─── Classes (a-z letters — digits are impractical for air writing) ───────────
CLASSES     = list("abcdefghijklmnopqrstuvwxyz")
NUM_CLASSES = len(CLASSES)   # 26

# ─── MediaPipe ────────────────────────────────────────────────────────────────
MIN_DETECTION_CONF = 0.7
MIN_TRACKING_CONF  = 0.7
NUM_LANDMARKS      = 21

# ─── Camera ───────────────────────────────────────────────────────────────────
CAMERA_ID = 0

# ─── Air writing ──────────────────────────────────────────────────────────────
AIR_CANVAS_SIZE     = 400
AIR_TRAIL_THICKNESS = 6
AIR_IMG_SIZE        = 64
MAX_TRAIL_POINTS    = 300
