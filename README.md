# Unique Gesture Recognition System using Hand Tracking / Air-Writing

A real-time hand gesture recognition system built with MediaPipe, TensorFlow, and OpenCV. Supports static ASL gesture classification (CNN + SVM) and dynamic air-writing recognition.

## Project Overview

| Component | Description |
|---|---|
| **Hand Tracking** | MediaPipe HandLandmarker — 21 3D landmarks per hand |
| **Static Gestures** | CNN trained on ASL dataset (36 classes: a–z, 0–9) |
| **Landmark SVM** | SVM on 42 normalized landmark features — 92.4% accuracy |
| **Air Writing** | Index finger trajectory → CNN → letter prediction |
| **Evaluation** | Confusion matrix, per-class accuracy, latency benchmark |

## System Architecture

```
Webcam Input
      |
MediaPipe Hand Detection
      |
Landmark Extraction (21 keypoints)
      |
Feature Processing
      |
Classifier (CNN / SVM)
      |
Prediction Output (Gesture / Letter)
      |
Performance Evaluation (Accuracy + Latency)
```

## Dataset

[ASL Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) — American Sign Language hand images  
- 36 classes (a–z, 0–9)  
- ~70 images per class  
- Multiple hand orientations and subjects

## Project Structure

```
CV Project/
├── data/
│   └── asl_dataset/        # ASL images (a-z, 0-9)
├── models/
│   ├── cnn_gesture.keras   # Trained CNN model
│   ├── landmark_svm.pkl    # Trained SVM model
│   └── hand_landmarker.task # MediaPipe hand model
├── results/
│   ├── landmark_features.csv
│   ├── svm_confusion_matrix.png
│   ├── cnn_confusion_matrix.png
│   ├── per_class_accuracy.png
│   └── error_distribution.png
├── config.py               # All paths and hyperparameters
├── preprocess.py           # Image preprocessing utilities
├── extract_landmarks.py    # MediaPipe landmark extraction
├── train_cnn.py            # CNN training (3-block Conv + BN + Dropout)
├── train_landmark.py       # SVM training on landmark features
├── real_time.py            # Live webcam recognition (CNN or SVM)
├── air_writing.py          # Air-writing demo
├── evaluate.py             # Full evaluation + charts
├── main.py                 # Single entry point
└── requirements.txt
```

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/Muktesh524/Unique-Gesture-Recognition-System-using-Hand-Tracking-Air-Writing.git
cd Unique-Gesture-Recognition-System-using-Hand-Tracking-Air-Writing

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the MediaPipe hand landmarker model
# Place hand_landmarker.task in the models/ folder
# Download from: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

## Usage

Run steps in order:

```bash
# Step 1 — Extract MediaPipe landmarks from dataset
python main.py --step landmarks

# Step 2a — Train SVM on landmark features (~92% accuracy)
python main.py --step train_svm

# Step 2b — Train CNN on images
python main.py --step train_cnn

# Step 3 — Full evaluation report and charts
python main.py --step evaluate

# Step 4 — Live webcam (CNN backend)
python main.py --step realtime

# Step 4 — Live webcam (SVM backend, lower latency)
python main.py --step realtime --mode svm

# Step 5 — Air writing demo
python main.py --step airwrite
```

## Performance Results

### SVM (Landmark Features)
- **Test Accuracy: 92.4%**
- Features: 42 (21 landmarks × x, y), wrist-normalised
- Kernel: RBF (C=10, gamma=scale)
- Very low inference latency

### CNN (Image-Based)
- **Architecture:** 3× Conv2D blocks + BatchNorm + Dropout
- Input: 64×64 grayscale hand ROI
- Output: 36 classes (softmax)
- Real-time inference <100ms per frame

## Air Writing

Write letters in the air with your index finger:

- System tracks **landmark 8** (index fingertip)
- Trajectory drawn on a blank canvas
- After **1.5 seconds of stillness**, CNN predicts the letter
- Prediction **locks** until new movement starts (no repeated triggers)
- Live preview canvas shown in corner of webcam feed

Controls: `SPACE` to clear | `ESC` to quit

## Tech Stack

- Python 3.13
- MediaPipe 0.10 (Tasks API)
- TensorFlow 2.20
- OpenCV 4.13
- scikit-learn 1.8

## License

MIT
