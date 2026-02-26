import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data", "asl_dataset")
MODEL_DIR       = os.path.join(BASE_DIR, "models")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")

CNN_MODEL_PATH          = os.path.join(MODEL_DIR, "cnn_gesture.keras")
LANDMARK_MODEL_PATH     = os.path.join(MODEL_DIR, "landmark_svm.pkl")
HAND_LANDMARKER_PATH    = os.path.join(MODEL_DIR, "hand_landmarker.task")

os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Dataset ──────────────────────────────────────────────────────────────────
IMG_SIZE    = 64          # resize all images to 64×64
BATCH_SIZE  = 32
EPOCHS      = 30
VAL_SPLIT   = 0.2
TEST_SPLIT  = 0.1

# ─── Classes ──────────────────────────────────────────────────────────────────
# All class labels present in the dataset (alphanumeric)
CLASSES = [str(i) for i in range(10)] + list("abcdefghijklmnopqrstuvwxyz")
NUM_CLASSES = len(CLASSES)           # 36

# ─── MediaPipe ────────────────────────────────────────────────────────────────
MIN_DETECTION_CONF  = 0.7
MIN_TRACKING_CONF   = 0.7
NUM_LANDMARKS       = 21
LANDMARK_FEATURES   = NUM_LANDMARKS * 2   # x, y per landmark

# ─── Real-time ────────────────────────────────────────────────────────────────
CAMERA_ID       = 0
FPS_TARGET      = 30
LATENCY_TARGET  = 100   # ms

# ─── Air writing ──────────────────────────────────────────────────────────────
AIR_CANVAS_SIZE     = 400
AIR_TRAIL_THICKNESS = 6
AIR_IMG_SIZE        = 64
MAX_TRAIL_POINTS    = 300
