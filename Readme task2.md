# CodeAlpha_EmotionRecognitionSpeech

**Task 2 — Machine Learning Internship @ CodeAlpha**

## Objective
Recognize human emotions (happy, angry, sad, neutral, etc.) from speech
audio using deep learning and speech signal processing.

## Approach
1. Extract **MFCC** (Mel-Frequency Cepstral Coefficients) + delta features
   from each audio clip using `librosa`.
2. Feed the resulting feature sequence into a **CNN + LSTM** network
   (Conv1D layers for local spectral patterns, LSTM layers for temporal
   dynamics across the utterance).
3. Evaluate with accuracy, precision, recall, F1-score, and a confusion
   matrix across emotion classes.

## Dataset
Download one of the following (not bundled — copyright/size restrictions):
- [RAVDESS](https://zenodo.org/record/1188976)
- [TESS](https://tspace.library.utoronto.ca/handle/1807/24487)
- [EMO-DB](http://emodb.bilderbar.info/download/)

Arrange the audio files into one sub-folder per emotion label:
```
dataset/
    happy/*.wav
    angry/*.wav
    sad/*.wav
    neutral/*.wav
    ...
```
(If your dataset uses RAVDESS-style filenames instead of folders, sort the
files into label sub-folders first — a short helper script for this can be
added on request.)

## How to run
```bash
pip install -r requirements.txt
python codealpha_emotionrecognitionspeech.py --data_dir ./dataset
```

## Outputs
- `training_history.png` — accuracy/loss curves
- `confusion_matrix.png`
- `speech_emotion_recognition_model.keras` — saved trained model

## Notes
- Class weighting is applied automatically to handle imbalanced emotion
  classes.
- `SAMPLE_RATE`, `DURATION`, `N_MFCC`, and `MAX_FRAMES` at the top of the
  script can be tuned for your dataset's clip lengths.

## Author
CodeAlpha Machine Learning Intern
