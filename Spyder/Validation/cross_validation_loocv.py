"""
Leave-One-Out Cross-Validation (LOOCV) — Preserved & Polished Original
======================================================================
Demonstrates LOOCV (every single row takes a turn as the test set) on your
original study-hours example, plus a quick note on when LOOCV is practical.
"""

import numpy as np
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.tree import DecisionTreeClassifier

# 1. Original practice dataset: Study Hours -> Result (0 = Fail, 1 = Pass)
X = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array([0, 0, 0, 1, 1, 1])

# 2. Model and LOOCV splitter (n_splits = n_samples = 6)
model = DecisionTreeClassifier(random_state=0)
loo = LeaveOneOut()

# 3. Evaluate across all 6 folds
scores = cross_val_score(model, X, y, cv=loo, scoring="accuracy")

print("=== LEAVE-ONE-OUT CROSS-VALIDATION (LOOCV) ===")
print("Accuracy of each fold :", scores)
print("Total folds           :", len(scores))
print(f"Average LOOCV Accuracy: {scores.mean():.4f} ({scores.mean() * 100:.2f}%)")
print(f"Std Deviation         : {scores.std():.4f}")
