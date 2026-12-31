"""
K-Fold & Stratified K-Fold Cross-Validation — Preserved & Upgraded Original
===========================================================================
Preserves your original 5-Fold Cross-Validation study-hours script and adds a
leak-free Pipeline + StratifiedKFold example on Scikit-learn's Breast Cancer
dataset so you can see how CV is used in real classification workflows.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Part 1: Original 5-Fold Cross-Validation practice example
print("=== PART 1: ORIGINAL 5-FOLD CV PRACTICE DEMO ===")
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

model = DecisionTreeClassifier(random_state=0)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=kf, scoring="accuracy")

print("Accuracy of each fold :", scores)
print("Total folds           :", len(scores))
print(f"Average Accuracy      : {scores.mean():.4f} ({scores.mean() * 100:.2f}%)")

# Part 2: Stratified 5-Fold CV with a leak-free Pipeline (Real Dataset)
print("\n=== PART 2: STRATIFIED 5-FOLD CV WITH PIPELINE (BREAST CANCER) ===")
cancer = load_breast_cancer()
pipe = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ]
)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipe, cancer.data, cancer.target, cv=skf, scoring="f1")

print("Fold F1-Scores :", np.round(cv_scores, 4))
print(f"Mean F1-Score  : {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
