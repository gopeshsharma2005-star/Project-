"""
KNN Regression — Salary Practice Script (Preserved Original)
============================================================
Preserves the original Salary KNN script with relative pathlib path
and graceful missing-CSV handling.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = REPO_ROOT / "datasets" / "SE.csv"

if not DATA_PATH.exists():
    print(f"Dataset not found: {DATA_PATH}")
    print("This preserved script requires your original 'SE.csv' dataset.")
    print("Place 'SE.csv' inside 'datasets/' and run again.")
    print("For a standalone runnable demo, run 'knn_regression.py' in this folder.")
    sys.exit(0)

dataset = pd.read_csv(DATA_PATH)
X = dataset[["YearsExperience"]]
y = dataset["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = make_pipeline(
    StandardScaler(),
    KNeighborsRegressor(n_neighbors=3, weights="distance"),
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"MAE      : {mean_absolute_error(y_test, y_pred):.2f}")
print(f"MSE      : {mean_squared_error(y_test, y_pred):.2f}")
print(f"RMSE     : {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
print(f"R2 Score : {r2_score(y_test, y_pred):.4f}")

new_data = pd.DataFrame({"YearsExperience": [1.8]})
prediction = model.predict(new_data)[0]
print(f"\nYears of Experience: 1.8 -> Predicted Salary: {prediction:.2f}")
