"""
train_cnn.py
────────────
Train a CNN directly on the ASL dataset images.
Produces a saved .keras model and evaluation charts.

Usage:
    python train_cnn.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

from config import (DATA_DIR, CNN_MODEL_PATH, RESULTS_DIR,
                    CLASSES, NUM_CLASSES, IMG_SIZE, BATCH_SIZE, EPOCHS)
from preprocess import load_and_preprocess


# ─── 1. Load dataset ──────────────────────────────────────────────────────────

def load_dataset():
    X, y = [], []

    for idx, label in enumerate(CLASSES):
        class_dir = os.path.join(DATA_DIR, label)
        if not os.path.isdir(class_dir):
            continue

        for fname in os.listdir(class_dir):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(class_dir, fname)
            try:
                img = load_and_preprocess(path)
                X.append(img)
                y.append(idx)
            except Exception:
                continue

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


# ─── 2. Build CNN ─────────────────────────────────────────────────────────────

def build_cnn(num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                      input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Classifier head
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    return model


# ─── 3. Plot helpers ──────────────────────────────────────────────────────────

def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"],    label="Train Acc")
    axes[0].plot(history.history["val_accuracy"], label="Val Acc")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"],    label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "cnn_training_history.png")
    plt.savefig(out)
    print(f"Training curves saved → {out}")
    plt.show()


# ─── 4. Main ──────────────────────────────────────────────────────────────────

def train():
    print("Loading dataset …")
    X, y = load_dataset()
    print(f"  Total samples: {len(X)}, Classes: {NUM_CLASSES}")

    X_tmp,  X_test,  y_tmp,  y_test  = train_test_split(
        X, y, test_size=0.10, random_state=42, stratify=y)
    X_train, X_val,  y_train, y_val   = train_test_split(
        X_tmp, y_tmp, test_size=0.11, random_state=42, stratify=y_tmp)

    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # Data augmentation
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=False,
    )
    datagen.fit(X_train)

    model = build_cnn()

    cbs = [
        callbacks.EarlyStopping(patience=7, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6),
        callbacks.ModelCheckpoint(CNN_MODEL_PATH, save_best_only=True),
    ]

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        callbacks=cbs,
    )

    # Final test evaluation
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n✅ Test Accuracy: {acc * 100:.2f}%  |  Loss: {loss:.4f}")

    plot_history(history)

    model.save(CNN_MODEL_PATH)
    print(f"Model saved → {CNN_MODEL_PATH}")

    return model, X_test, y_test


if __name__ == "__main__":
    train()
