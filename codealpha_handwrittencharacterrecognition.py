"""
CodeAlpha Machine Learning Internship
Task 3: Handwritten Character Recognition
-------------------------------------------
Objective: Identify handwritten characters/digits using a Convolutional
Neural Network (CNN).

Dataset : MNIST (digits, 0-9) via tf.keras.datasets, or EMNIST (letters)
          if you download it separately from https://www.nist.gov/itl/
          products-and-services/emnist-dataset and place it as .npy/.csv
Model   : CNN (Conv2D + MaxPooling + Dense layers)

Requirements: tensorflow>=2.15, numpy, matplotlib, scikit-learn

Run:
    pip install -r requirements.txt
    python codealpha_handwrittencharacterrecognition.py

Author: <your name>
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

RANDOM_STATE = 42
tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def load_data():
    """
    Loads the MNIST handwritten digits dataset (60,000 train / 10,000 test,
    28x28 grayscale images, digits 0-9).

    To use EMNIST (letters) instead, replace this function to load your
    downloaded EMNIST .npy/.csv files with the same (images, labels) shape
    convention, and update NUM_CLASSES below accordingly.
    """
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    return x_train, y_train, x_test, y_test


def preprocess(x_train, y_train, x_test, y_test, num_classes):
    # Normalize pixel values to [0, 1] and add the channel dimension
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, -1)  # (N, 28, 28, 1)
    x_test = np.expand_dims(x_test, -1)

    y_train_cat = to_categorical(y_train, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)

    return x_train, y_train_cat, x_test, y_test_cat


def build_cnn(input_shape, num_classes):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    plt.close()


def plot_sample_predictions(model, x_test, y_test_labels, n=10):
    idx = np.random.choice(len(x_test), n, replace=False)
    preds = np.argmax(model.predict(x_test[idx]), axis=1)

    fig, axes = plt.subplots(1, n, figsize=(15, 2))
    for i, ax in enumerate(axes):
        ax.imshow(x_test[idx[i]].squeeze(), cmap="gray")
        color = "green" if preds[i] == y_test_labels[idx[i]] else "red"
        ax.set_title(f"P:{preds[i]}\nT:{y_test_labels[idx[i]]}", color=color, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("sample_predictions.png", dpi=150)
    plt.close()


def main():
    NUM_CLASSES = 10  # 10 digits for MNIST; change if using EMNIST letters

    print("Loading MNIST dataset...")
    x_train, y_train, x_test, y_test = load_data()
    print(f"Train: {x_train.shape}, Test: {x_test.shape}")

    x_train_p, y_train_cat, x_test_p, y_test_cat = preprocess(
        x_train, y_train, x_test, y_test, NUM_CLASSES
    )

    model = build_cnn(input_shape=(28, 28, 1), num_classes=NUM_CLASSES)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2
        ),
    ]

    history = model.fit(
        x_train_p, y_train_cat,
        validation_split=0.1,
        epochs=15,
        batch_size=128,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test_p, y_test_cat, verbose=0)
    print(f"\nTest Accuracy: {test_acc:.4f} | Test Loss: {test_loss:.4f}")

    y_pred = np.argmax(model.predict(x_test_p), axis=1)
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix - Handwritten Digit Recognition")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    plot_history(history)
    plot_sample_predictions(model, x_test_p, y_test)

    model.save("handwritten_char_recognition_model.keras")
    print("\nModel saved to 'handwritten_char_recognition_model.keras'")


if __name__ == "__main__":
    main()
