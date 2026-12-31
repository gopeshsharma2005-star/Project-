"""
XGBoost Student Pass/Fail Demo (Preserved Original — Optional Dependency)
=========================================================================
Preserves your original XGboost.py learning script with a safe ImportError
check so it prints installation instructions cleanly when `xgboost` is not
installed, plus ROC-AUC & Log Loss evaluation when installed.
"""

import sys

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBClassifier
except ImportError:
    print("Optional dependency 'xgboost' is not installed in this Python environment.")
    print("Install it with: pip install xgboost")
    print("Then re-run this script in Spyder or terminal.")
    sys.exit(0)

# 1. Original student dataset
data = {
    "StudyHours": [
        1, 2, 3, 4, 5, 6, 7, 8, 2, 4,
        6, 7, 3, 5, 8, 9, 1, 3, 6, 9,
    ],
    "Attendance": [
        40, 45, 50, 55, 60, 65, 70, 85, 42, 58,
        68, 75, 48, 62, 88, 95, 35, 52, 72, 98,
    ],
    "Result": [
        0, 0, 0, 0, 1, 1, 1, 1, 0, 0,
        1, 1, 0, 1, 1, 1, 0, 0, 1, 1,
    ],
}
df = pd.DataFrame(data)

X = df[["StudyHours", "Attendance"]]
y = df["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = XGBClassifier(
    n_estimators=50,
    max_depth=3,
    learning_rate=0.1,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(f"Model Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC        : {roc_auc_score(y_test, y_prob):.4f}")
print(f"Log Loss       : {log_loss(y_test, y_prob):.4f}")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

new_student = pd.DataFrame({"StudyHours": [6], "Attendance": [75]})
prediction = model.predict(new_student)[0]
print("\nPredicted Result (6 hrs, 75% attendance):", "Pass" if prediction == 1 else "Fail")
