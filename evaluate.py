"""
evaluate.py
───────────
Comprehensive evaluation of the trained CNN model on the ASL dataset.
Produces:
  - Per-class accuracy table
  - Confusion matrix heatmap
  - Precision / Recall / F1 report
  - Top-5 misclassified samples

Usage:
    python evaluate.py
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score)
from sklearn.model_selection import train_test_split

from config import (DATA_DIR, CNN_MODEL_PATH, RESULTS_DIR,
                    CLASSES, NUM_CLASSES, IMG_SIZE)
from preprocess import load_and_preprocess


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_test_set():
    X, y = [], []
    for idx, label in enumerate(CLASSES):
        class_dir = os.path.join(DATA_DIR, label)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            try:
                img = load_and_preprocess(os.path.join(class_dir, fname))
                X.append(img)
                y.append(idx)
            except Exception:
                continue
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42, stratify=y)
    return X_test, y_test


def measure_latency(model, sample_input: np.ndarray,
                    n_runs: int = 100) -> dict:
    """Return mean / min / max latency in ms over n_runs inferences."""
    # Warm-up
    model.predict(sample_input, verbose=0)

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model.predict(sample_input, verbose=0)
        times.append((time.perf_counter() - t0) * 1000)

    return {"mean_ms": np.mean(times),
            "min_ms":  np.min(times),
            "max_ms":  np.max(times)}


# ─── Main evaluation ──────────────────────────────────────────────────────────

def evaluate():
    if not os.path.exists(CNN_MODEL_PATH):
        raise FileNotFoundError(
            f"No trained CNN found at {CNN_MODEL_PATH}.\n"
            "Run:  python train_cnn.py  first."
        )

    model = tf.keras.models.load_model(CNN_MODEL_PATH)
    print(f"Loaded model from {CNN_MODEL_PATH}")

    print("Loading test set …")
    X_test, y_test = load_test_set()
    print(f"  Test samples: {len(X_test)}")

    # ── Predictions ──
    y_prob = model.predict(X_test, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)

    overall_acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Overall Test Accuracy: {overall_acc * 100:.2f}%")

    # ── Classification report ──
    report = classification_report(
        y_test, y_pred,
        target_names=CLASSES,
        output_dict=True,
    )
    report_df = pd.DataFrame(report).transpose().round(3)
    print("\nClassification Report:")
    print(report_df.to_string())

    report_path = os.path.join(RESULTS_DIR, "classification_report.csv")
    report_df.to_csv(report_path)
    print(f"\nReport saved → {report_path}")

    # ── Confusion matrix ──
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(16, 14))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("CNN Confusion Matrix — ASL Gesture Recognition")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = os.path.join(RESULTS_DIR, "cnn_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    print(f"Confusion matrix saved → {cm_path}")
    plt.show()

    # ── Per-class accuracy bar chart ──
    per_class_acc = {}
    for idx, label in enumerate(CLASSES):
        mask = y_test == idx
        if mask.sum() == 0:
            continue
        per_class_acc[label] = accuracy_score(y_test[mask], y_pred[mask])

    labels  = list(per_class_acc.keys())
    values  = list(per_class_acc.values())
    colours = ["#2ecc71" if v >= 0.9 else "#e74c3c" for v in values]

    plt.figure(figsize=(16, 5))
    bars = plt.bar(labels, values, color=colours)
    plt.axhline(np.mean(values), color="navy", linestyle="--",
                label=f"Mean: {np.mean(values):.2%}")
    plt.ylim(0, 1.05)
    plt.xlabel("Gesture Class")
    plt.ylabel("Accuracy")
    plt.title("Per-Class Recognition Accuracy")
    plt.legend()
    plt.tight_layout()
    bar_path = os.path.join(RESULTS_DIR, "per_class_accuracy.png")
    plt.savefig(bar_path, dpi=150)
    print(f"Per-class accuracy chart saved → {bar_path}")
    plt.show()

    # ── Error distribution ──
    error_counts = {CLASSES[idx]: int((y_test == idx).sum() - (y_pred[y_test == idx] == idx).sum())
                    for idx in range(NUM_CLASSES)
                    if (y_test == idx).sum() > 0}
    error_counts = dict(sorted(error_counts.items(), key=lambda x: -x[1]))

    plt.figure(figsize=(16, 5))
    plt.bar(error_counts.keys(), error_counts.values(), color="#e67e22")
    plt.xlabel("Gesture Class")
    plt.ylabel("Number of Errors")
    plt.title("Error Distribution Per Class")
    plt.tight_layout()
    err_path = os.path.join(RESULTS_DIR, "error_distribution.png")
    plt.savefig(err_path, dpi=150)
    print(f"Error distribution saved → {err_path}")
    plt.show()

    # ── Latency benchmark ──
    single = X_test[:1]
    lat    = measure_latency(model, single, n_runs=100)
    print(f"\n⏱  Inference Latency (single image):")
    print(f"   Mean: {lat['mean_ms']:.2f} ms")
    print(f"   Min:  {lat['min_ms']:.2f} ms")
    print(f"   Max:  {lat['max_ms']:.2f} ms")
    target_ok = "✅" if lat["mean_ms"] < 100 else "⚠️"
    print(f"   Target (<100 ms): {target_ok}")

    # ── Summary ──
    summary = {
        "Overall Accuracy":  f"{overall_acc * 100:.2f}%",
        "Mean Latency (ms)": f"{lat['mean_ms']:.2f}",
        "Min Latency (ms)":  f"{lat['min_ms']:.2f}",
        "Max Latency (ms)":  f"{lat['max_ms']:.2f}",
        "Test Samples":      len(X_test),
        "Num Classes":       NUM_CLASSES,
    }
    print("\n─── Summary ───────────────────────────────────")
    for k, v in summary.items():
        print(f"  {k:<25} {v}")

    return summary


if __name__ == "__main__":
    evaluate()
