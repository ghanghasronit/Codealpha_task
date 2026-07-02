"""
CodeAlpha Machine Learning Internship
Task 1: Credit Scoring Model
--------------------------------------
Objective: Predict an individual's creditworthiness (good/bad credit risk)
using past financial data such as income, debts, and payment history.

Models used : Logistic Regression, Decision Tree, Random Forest
Metrics     : Accuracy, Precision, Recall, F1-Score, ROC-AUC

Author: <your name>
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import joblib

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# ---------------------------------------------------------------------
# 1. DATA LOADING
# ---------------------------------------------------------------------
def load_data(csv_path: str = None) -> pd.DataFrame:
    """
    Loads a credit-scoring dataset.

    If `csv_path` is given, it must contain at least these columns:
        income, age, debts, payment_history, num_credit_lines,
        loan_amount, credit_history_years, default (0/1 target)

    If no CSV is supplied, a realistic SYNTHETIC dataset is generated
    so the pipeline can be run end-to-end for demonstration purposes.
    Replace this with a real dataset such as the "German Credit Data"
    or "Give Me Some Credit" dataset (Kaggle/UCI) for production use.
    """
    if csv_path:
        return pd.read_csv(csv_path)

    n_samples = 3000
    income = np.random.normal(55000, 20000, n_samples).clip(8000, 250000)
    age = np.random.randint(21, 70, n_samples)
    debts = np.random.normal(15000, 10000, n_samples).clip(0, 120000)
    payment_history = np.random.uniform(0, 1, n_samples)  # 1 = always on time
    num_credit_lines = np.random.randint(0, 15, n_samples)
    loan_amount = np.random.normal(20000, 12000, n_samples).clip(500, 100000)
    credit_history_years = np.random.randint(0, 30, n_samples)

    debt_to_income = debts / income

    # Construct a realistic probability of default from the features
    risk_score = (
        -0.00003 * income
        + 3.5 * debt_to_income
        - 2.8 * payment_history
        + 0.05 * num_credit_lines
        + 0.00002 * loan_amount
        - 0.03 * credit_history_years
        - 0.01 * age
    )
    prob_default = 1 / (1 + np.exp(-risk_score))
    default = np.random.binomial(1, prob_default)

    df = pd.DataFrame({
        "income": income,
        "age": age,
        "debts": debts,
        "payment_history": payment_history,
        "num_credit_lines": num_credit_lines,
        "loan_amount": loan_amount,
        "credit_history_years": credit_history_years,
        "debt_to_income": debt_to_income,
        "default": default,
    })
    return df


# ---------------------------------------------------------------------
# 2. TRAIN / EVALUATE
# ---------------------------------------------------------------------
def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }
    print(f"\n===== {name} =====")
    for k, v in metrics.items():
        if k != "Model":
            print(f"{k:10s}: {v:.4f}")
    print(classification_report(y_test, y_pred, target_names=["No Default", "Default"]))
    return metrics, y_proba


def main():
    print("Loading data...")
    df = load_data()  # pass csv_path="your_dataset.csv" to use real data
    print(df.head())
    print("\nClass balance:\n", df["default"].value_counts(normalize=True))

    X = df.drop(columns=["default"])
    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, random_state=RANDOM_STATE
        ),
    }

    results = []
    roc_data = {}
    best_model, best_name, best_auc = None, None, -1

    for name, model in models.items():
        # Tree-based models don't need scaling, but it doesn't hurt them
        model.fit(X_train_scaled, y_train)
        metrics, y_proba = evaluate_model(name, model, X_test_scaled, y_test)
        results.append(metrics)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, metrics["ROC-AUC"])

        if metrics["ROC-AUC"] > best_auc:
            best_auc, best_name, best_model = metrics["ROC-AUC"], name, model

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    print("\n=== Model Comparison ===")
    print(results_df.to_string(index=False))
    results_df.to_csv("model_comparison.csv", index=False)

    # ---------------- Plots ----------------
    plt.figure(figsize=(7, 6))
    for name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Credit Scoring Models")
    plt.legend()
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=150)
    plt.close()

    y_pred_best = best_model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Default", "Default"],
                yticklabels=["No Default", "Default"])
    plt.title(f"Confusion Matrix - {best_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=X.columns)
        importances.sort_values().plot(kind="barh", figsize=(7, 5))
        plt.title(f"Feature Importance - {best_name}")
        plt.tight_layout()
        plt.savefig("feature_importance.png", dpi=150)
        plt.close()

    # ---------------- Save artifacts ----------------
    joblib.dump(best_model, "credit_scoring_best_model.pkl")
    joblib.dump(scaler, "credit_scoring_scaler.pkl")
    print(f"\nBest model: {best_name} (ROC-AUC={best_auc:.4f}) saved to "
          f"'credit_scoring_best_model.pkl'")


if __name__ == "__main__":
    main()
