# CodeAlpha_CreditScoringModel

**Task 1 — Machine Learning Internship @ CodeAlpha**

## Objective
Predict an individual's creditworthiness (likelihood of loan default) from
financial history using classification algorithms.

## Approach
- Features: income, age, debts, payment history, number of credit lines,
  loan amount, credit history length, debt-to-income ratio.
- Models compared: **Logistic Regression**, **Decision Tree**, **Random Forest**.
- Evaluation: Accuracy, Precision, Recall, F1-Score, ROC-AUC, confusion matrix,
  ROC curve, feature importance.

## Dataset
The script ships with a **synthetic but realistic** credit dataset generator
so it runs immediately with no download required. For a real submission,
swap in a public dataset such as:
- [German Credit Data (UCI)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
- [Give Me Some Credit (Kaggle)](https://www.kaggle.com/c/GiveMeSomeCredit)

To use your own CSV, edit `load_data(csv_path="your_file.csv")` in the script
(the CSV needs the columns listed above plus a binary `default` target).

## How to run
```bash
pip install -r requirements.txt
python codealpha_creditscoringmodel.py
```

## Outputs
- `model_comparison.csv` — metrics table for all three models
- `roc_curve.png`, `confusion_matrix.png`, `feature_importance.png`
- `credit_scoring_best_model.pkl`, `credit_scoring_scaler.pkl` — saved best model

## Results (synthetic data example)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.853 | 0.725 | 0.420 | 0.532 | 0.832 |
| Random Forest | 0.850 | 0.764 | 0.353 | 0.483 | 0.830 |
| Decision Tree | 0.848 | 0.759 | 0.345 | 0.474 | 0.702 |

## Author
CodeAlpha Machine Learning Intern
