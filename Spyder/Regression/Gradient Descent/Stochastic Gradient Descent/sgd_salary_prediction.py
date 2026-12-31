"""
Stochastic Gradient Descent (SGD) — Salary Prediction (Preserved & Fixed Original)
==================================================================================
Preserves the original SGD Salary script, fixed to:
- Use relative pathlib path + missing-CSV message
- Add StandardScaler (critical so SGDRegressor converges properly!)
- Fix the copy-pasted comment ("Predict marks..." -> "Predict salary...")
- Add train/test split and regression metrics
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_PATH = REPO_ROOT / "datasets" / "SE.csv"

if not DATA_PATH.exists():
    print(f"Dataset not found: {DATA_PATH}")
    print("This preserved script requires your original 'SE.csv' dataset.")
    print("Place 'SE.csv' inside 'datasets/' and run again.")
    print("For a standalone runnable demo, run 'sgd_marks_prediction.py' in this folder.")
    sys.exit(0)

dataset = pd.read_csv(DATA_PATH)
X = dataset.iloc[:, 0:1]
y = dataset.iloc[:, 1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = make_pipeline(
    StandardScaler(),
    SGDRegressor(
        max_iter=2000,
        tol=1e-4,
        learning_rate="constant",
        eta0=0.01,
        random_state=42,
    ),
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"MAE      : {mean_absolute_error(y_test, y_pred):.2f}")
print(f"RMSE     : {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
print(f"R2 Score : {r2_score(y_test, y_pred):.4f}")

# Predict salary for 1.8 years of experience
new_exp = pd.DataFrame({X.columns[0]: [1.8]})
prediction = model.predict(new_exp)[0]
print(f"\nPredicted Salary (1.8 years experience): {prediction:.2f}")
