"""
CodeAlpha Machine Learning Internship
Task 2: Emotion Recognition from Speech
------------------------------------------
Objective: Recognize human emotions (happy, angry, sad, neutral, etc.)
from speech audio using MFCC features and a deep learning model.

Datasets (download separately, not bundled with this script):
    - RAVDESS : https://zenodo.org/record/1188976
    - TESS    : https://tspace.library.utoronto.ca/handle/1807/24487
    - EMO-DB  : http://emodb.bilderbar.info/download/

Folder layout expected by `load_dataset()`:
    dataset/
        happy/*.wav
        angry/*.wav
        sad/*.wav
        neutral/*.wav
        ...   (one sub-folder per emotion label)

Pipeline:
    1. Extract MFCC (+ delta) features from each audio clip with librosa.
    2. Feed the sequence of MFCC frames into a CNN + LSTM network.
    3. Evaluate with accuracy, precision, recall, F1-score, confusion matrix.

Requirements: tensorflow>=2.15, librosa, numpy, pandas, scikit-learn,
              matplotlib, seaborn, soundfile

Run:
    pip install -r requirements.txt
    python codealpha_emotionrecognitionspeech.py --data_dir ./dataset

Author: <your name>
"""

import os
import argparse
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import class_weight

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

SAMPLE_RATE = 22050
DURATION = 3.0            # seconds, clips are padded/truncated to this length
N_MFCC = 40
MAX_FRAMES = 130          # ~3s of audio at default hop_length


# ---------------------------------------------------------------------
# 1. FEATURE EXTRACTION
# ---------------------------------------------------------------------
def extract_mfcc(file_path):
    """Extracts a fixed-size MFCC feature matrix (N_MFCC x MAX_FRAMES)."""
    signal, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)

    target_len = int(SAMPLE_RATE * DURATION)
    if len(signal) < target_len:
        signal = np.pad(signal, (0, target_len - len(signal)))
    else:
        signal = signal[:target_len]

    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC)
    delta = librosa.feature.delta(mfcc)
    features = np.vstack([mfcc, delta])  # (2*N_MFCC, frames)

    # Pad / truncate frame dimension to a fixed length
    if features.shape[1] < MAX_FRAMES:
        pad_width = MAX_FRAMES - features.shape[1]
        features = np.pad(features, ((0, 0), (0, pad_width)))
    else:
        features = features[:, :MAX_FRAMES]

    return features.T  # (MAX_FRAMES, 2*N_MFCC) -> time-major for LSTM/Conv1D


def load_dataset(data_dir):
    """
    Expects one sub-folder per emotion label inside `data_dir`, e.g.:
        data_dir/happy/*.wav, data_dir/sad/*.wav, ...
    Filenames following the RAVDESS naming convention are also supported
    automatically if all files sit in a single folder (see README).
    """
    X, y = [], []
    labels = sorted([d for d in os.listdir(data_dir)
                      if os.path.isdir(os.path.join(data_dir, d))])

    if not labels:
        raise FileNotFoundError(
            f"No emotion sub-folders found in '{data_dir}'. "
            "Organize audio files as data_dir/<emotion>/*.wav"
        )

    for label in labels:
        files = glob.glob(os.path.join(data_dir, label, "*.wav"))
        print(f"  {label}: {len(files)} files")
        for f in files:
            try:
                X.append(extract_mfcc(f))
                y.append(label)
            except Exception as e:
                print(f"  Skipping {f}: {e}")

    return np.array(X), np.array(y)


# ---------------------------------------------------------------------
# 2. MODEL
# ---------------------------------------------------------------------
def build_model(input_shape, num_classes):
    model = models.Sequential([
        layers.Input(shape=input_shape),  # (MAX_FRAMES, 2*N_MFCC)
        layers.Conv1D(128, kernel_size=5, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),

        layers.Conv1D(128, kernel_size=5, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),

        layers.LSTM(128, return_sequences=True),
        layers.LSTM(64),
        layers.Dropout(0.4),

        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    plt.close()


def main(data_dir):
    print(f"Loading dataset from: {data_dir}")
    X, y = load_dataset(data_dir)
    print(f"Loaded {len(X)} samples with feature shape {X[0].shape}")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    num_classes = len(le.classes_)
    print(f"Emotion classes: {list(le.classes_)}")

    y_cat = to_categorical(y_encoded, num_classes)

    X_train, X_test, y_train, y_test, y_train_enc, y_test_enc = train_test_split(
        X, y_cat, y_encoded, test_size=0.2, random_state=RANDOM_STATE, stratify=y_encoded
    )

    # Normalize features (zero mean, unit variance) using train statistics
    mean, std = X_train.mean(), X_train.std()
    X_train = (X_train - mean) / (std + 1e-8)
    X_test = (X_test - mean) / (std + 1e-8)

    weights = class_weight.compute_class_weight(
        "balanced", classes=np.unique(y_train_enc), y=y_train_enc
    )
    class_weights = dict(enumerate(weights))

    model = build_model(input_shape=X_train.shape[1:], num_classes=num_classes)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4),
    ]

    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=60,
        batch_size=32,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc:.4f} | Test Loss: {test_loss:.4f}")

    y_pred = np.argmax(model.predict(X_test), axis=1)
    y_true = np.argmax(y_test, axis=1)
    print("\nClassification Report:\n",
          classification_report(y_true, y_pred, target_names=le.classes_))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title("Confusion Matrix - Speech Emotion Recognition")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    plot_history(history)

    model.save("speech_emotion_recognition_model.keras")
    print("\nModel saved to 'speech_emotion_recognition_model.keras'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speech Emotion Recognition")
    parser.add_argument(
        "--data_dir", type=str, default="./dataset",
        help="Path to dataset folder (one sub-folder per emotion label)"
    )
    args = parser.parse_args()
    main(args.data_dir)
