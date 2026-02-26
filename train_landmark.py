"""
train_landmark.py
─────────────────
Train an SVM classifier on MediaPipe landmark features extracted from
the ASL dataset. Faster to train than CNN and strong for static gestures.

Run extract_landmarks.py first to generate landmark_features.csv.

Usage:
    python train_landmark.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from config import RESULTS_DIR, LANDMARK_MODEL_PATH, CLASSES


CSV_PATH = os.path.join(RESULTS_DIR, "landmark_features.csv")


def load_landmark_data():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"Landmark CSV not found at {CSV_PATH}.\n"
            "Run:  python extract_landmarks.py  first."
        )

    df = pd.read_csv(CSV_PATH)
    X = df.iloc[:, :-1].values.astype(np.float32)
    y_raw = df.iloc[:, -1].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    return X, y, le


def train():
    print("Loading landmark features …")
    X, y, le = load_landmark_data()
    print(f"  Samples: {len(X)} | Features: {X.shape[1]} | Classes: {len(le.classes_)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print("Training SVM (RBF kernel) …")
    clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    print(f"\n✅ SVM Test Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=le.classes_))

    # Confusion matrix
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title("SVM Confusion Matrix — Landmark Features")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "svm_confusion_matrix.png")
    plt.savefig(out)
    print(f"Confusion matrix saved → {out}")
    plt.show()

    # Persist model + label encoder
    with open(LANDMARK_MODEL_PATH, "wb") as f:
        pickle.dump({"model": clf, "encoder": le}, f)
    print(f"SVM model saved → {LANDMARK_MODEL_PATH}")

    return clf, le


if __name__ == "__main__":
    train()
