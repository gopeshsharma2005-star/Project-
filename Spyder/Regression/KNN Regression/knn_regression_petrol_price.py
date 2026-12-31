"""
KNN Regression — Petrol Price Practice Script (Preserved Original)
==================================================================
Preserves the original Petrol Price KNN script with relative pathlib path,
train/test evaluation, and graceful missing-CSV handling.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = REPO_ROOT / "datasets" / "Petrol_Price_1_Year_Dataset.csv"

if not DATA_PATH.exists():
    print(f"Dataset not found: {DATA_PATH}")
    print("This preserved script requires your original 'Petrol_Price_1_Year_Dataset.csv'.")
    print("Place the CSV inside 'datasets/' and run again.")
    print("For a standalone runnable demo, run 'knn_regression.py' in this folder.")
    sys.exit(0)

dataset = pd.read_csv(DATA_PATH)
dataset.columns = dataset.columns.str.strip()
X = dataset.iloc[:, 1:2].apply(pd.to_numeric, errors="coerce")
y = pd.to_numeric(dataset.iloc[:, 2], errors="coerce")

valid_rows = y.notna()
X = X.loc[valid_rows]
y = y.loc[valid_rows]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = make_pipeline(
    SimpleImputer(strategy="mean"),
    StandardScaler(),
    KNeighborsRegressor(n_neighbors=3, weights="distance"),
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"MAE      : {mean_absolute_error(y_test, y_pred):.4f}")
print(f"RMSE     : {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
print(f"R2 Score : {r2_score(y_test, y_pred):.4f}")

new_data = pd.DataFrame({X.columns[0]: [70]})
prediction = model.predict(new_data)[0]
print(f"\nCrude Oil Price: 70 USD/barrel -> Predicted Petrol Price: {prediction:.2f} per litre")
