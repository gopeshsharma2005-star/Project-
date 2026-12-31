"""
XGBoost Classification (Optional Dependency) — Beginner-Friendly Implementation
===============================================================================
Extreme Gradient Boosting for binary classification on Scikit-learn's Breast
Cancer dataset with L1/L2 tree regularization and full classification metrics.

NOTE: `xgboost` is an OPTIONAL dependency (not installed by default).
To install it in your Anaconda environment, run:
    pip install xgboost

Run directly in Spyder (F5) or via terminal:
    python xgboost_classification.py
"""

import sys

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# Safely check for optional xgboost package
try:
    from xgboost import XGBClassifier
except ImportError:
    print("Optional dependency 'xgboost' is not installed in this Python environment.")
    print("To run XGBoost Classification, install it using:")
    print("    pip install xgboost")
    print("Or install all optional libraries from the repository root:")
    print("    pip install -r requirements-optional.txt")
    sys.exit(0)

# Load dataset
cancer = load_breast_cancer(as_frame=True)
X = cancer.data
y = cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Train XGBoost Classifier
xgb_model = XGBClassifier(
    n_estimators=120,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
)
xgb_model.fit(X_train, y_train)

y_pred = xgb_model.predict(X_test)
y_prob = xgb_model.predict_proba(X_test)[:, 1]

print("=== MODEL EVALUATION (XGBOOST CLASSIFIER) ===")
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score  : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC    : {average_precision_score(y_test, y_prob):.4f}")
print(f"Log Loss  : {log_loss(y_test, y_prob):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=cancer.target_names))

imp_df = pd.DataFrame(
    {"Feature": X.columns, "Importance": xgb_model.feature_importances_.round(4)}
).sort_values(by="Importance", ascending=False)
print("=== TOP 8 FEATURE IMPORTANCES ===")
print(imp_df.head(8).to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 4.5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=cancer.target_names, cmap="Blues", ax=ax
)
ax.set_title("XGBoost Classification — Confusion Matrix")
plt.tight_layout()
plt.show()
