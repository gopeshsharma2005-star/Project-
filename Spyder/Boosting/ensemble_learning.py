"""
Ensemble Learning Comparison: Bagging, AdaBoost & Stacking (Preserved & Upgraded)
=================================================================================
Preserves your original student Pass/Fail ensemble learning script comparing
Bagging, AdaBoost, and Stacking, upgraded with full classification metrics
(Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix).
"""

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Original sample dataset (StudyHours & Attendance -> Pass)
data = {
    "StudyHours": [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 2,
        3, 4, 5, 6, 7, 8, 9, 1, 5, 7,
        2, 4, 6, 8, 3, 9, 5, 6, 1, 8,
    ],
    "Attendance": [
        30, 40, 50, 60, 70, 80, 90, 95, 98, 35,
        45, 65, 75, 85, 92, 96, 99, 25, 55, 88,
        42, 62, 82, 94, 48, 97, 72, 78, 20, 93,
    ],
    "Pass": [
        0, 0, 0, 0, 1, 1, 1, 1, 1, 0,
        0, 1, 1, 1, 1, 1, 1, 0, 0, 1,
        0, 0, 1, 1, 0, 1, 1, 1, 0, 1,
    ],
}
df = pd.DataFrame(data)

# 2. Separate features and target
X = df[["StudyHours", "Attendance"]]
y = df["Pass"]

# 3. Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# 4. Base models
decision_tree = DecisionTreeClassifier(max_depth=2, random_state=42)
logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))

# 5. Bagging, Boosting (AdaBoost), and Stacking ensembles
bagging_model = BaggingClassifier(
    estimator=decision_tree, n_estimators=10, random_state=42
)
boosting_model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1), n_estimators=10, random_state=42
)
stacking_model = StackingClassifier(
    estimators=[("tree", decision_tree), ("logistic", logistic), ("knn", knn)],
    final_estimator=LogisticRegression(),
    cv=3,
)

# 6. Train and evaluate all three ensembles
models = {
    "Bagging": bagging_model,
    "AdaBoost": boosting_model,
    "Stacking": stacking_model,
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(f"\n=== Algorithm: {name} ===")
    print("Actual    :", y_test.tolist())
    print("Predicted :", y_pred.tolist())
    print(f"Accuracy  : {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(f"Precision : {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall    : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-Score  : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 7. Predict for a new student using Stacking
new_student = pd.DataFrame({"StudyHours": [6], "Attendance": [85]})
prediction = stacking_model.predict(new_student)[0]
print("\nNew Student Prediction (6 hrs, 85% attendance):", "PASS" if prediction == 1 else "FAIL")
