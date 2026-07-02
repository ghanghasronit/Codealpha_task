# CodeAlpha_HandwrittenCharacterRecognition

**Task 3 — Machine Learning Internship @ CodeAlpha**

## Objective
Identify handwritten characters (digits) from images using a Convolutional
Neural Network (CNN).

## Approach
- Dataset: **MNIST** (60,000 train / 10,000 test, 28x28 grayscale digit images),
  auto-downloaded via `tf.keras.datasets.mnist`.
- Model: CNN with 2 convolutional blocks (Conv2D + BatchNorm + MaxPooling +
  Dropout) followed by dense layers and softmax output.
- Callbacks: EarlyStopping + ReduceLROnPlateau to prevent overfitting.
- Evaluation: accuracy/loss curves, classification report, confusion matrix,
  sample prediction visualization.

## Extending to full character/word recognition
- For letters, swap in the **EMNIST** dataset (balanced/letters split) from
  https://www.nist.gov/itl/products-and-services/emnist-dataset and update
  `NUM_CLASSES` and `load_data()` accordingly.
- For word/sentence recognition, replace the classifier head with a CRNN
  (CNN feature extractor + BiLSTM + CTC loss) — see the "Notes" section
  in the script's docstring for architecture guidance.

## How to run
```bash
pip install -r requirements.txt
python codealpha_handwrittencharacterrecognition.py
```
> Requires an internet connection on first run to auto-download MNIST
> (cached locally afterward by Keras).

## Outputs
- `training_history.png` — accuracy/loss curves
- `confusion_matrix.png`
- `sample_predictions.png` — example predictions vs. ground truth
- `handwritten_char_recognition_model.keras` — saved trained model

## Expected performance
This CNN architecture typically reaches **~99% test accuracy** on MNIST
within 10–15 epochs.

## Author
CodeAlpha Machine Learning Intern
