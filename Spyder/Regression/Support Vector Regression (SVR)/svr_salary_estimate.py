"""
SVR — Salary Estimate Practice Script (Preserved & Fixed Original)
==================================================================
Preserves the original Salary SVR script, upgraded with StandardScaler pipeline,
train/test split, metrics, accurate RBF title (was mislabeled Polynomial), and
graceful missing-CSV handling.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = REPO_ROOT / "datasets" / "SE.csv"

if not DATA_PATH.exists():
    print(f"Dataset not found: {DATA_PATH}")
    print("This preserved script requires your original 'SE.csv' dataset.")
    print("Place 'SE.csv' inside 'datasets/' and run again.")
    print("For a standalone runnable demo, run 'support_vector_regression.py' in this folder.")
    sys.exit(0)

dataset = pd.read_csv(DATA_PATH)
X = dataset.iloc[:, 0:1]
y = dataset.iloc[:, 1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

regressor = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10000.0, epsilon=100.0))
regressor.fit(X_train, y_train)

y_pred = regressor.predict(X_test)
print(f"MAE      : {mean_absolute_error(y_test, y_pred):.2f}")
print(f"RMSE     : {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
print(f"R2 Score : {r2_score(y_test, y_pred):.4f}")

new_exp = pd.DataFrame({X.columns[0]: [6.5]})
print(f"Predicted Salary (6.5 years experience): {regressor.predict(new_exp)[0]:.2f}")

x_grid = pd.DataFrame(
    {X.columns[0]: np.linspace(X.iloc[:, 0].min(), X.iloc[:, 0].max(), 200)}
)
plt.figure(figsize=(8, 5))
plt.scatter(X, y, color="red", label="Actual Data")
plt.plot(x_grid.iloc[:, 0], regressor.predict(x_grid), color="blue", label="Scaled SVR (RBF)")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("SVR Salary Prediction (RBF Kernel)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
