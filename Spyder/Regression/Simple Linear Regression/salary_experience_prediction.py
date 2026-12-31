"""
Simple Linear Regression — Salary vs Experience Practice Script (Preserved Original)
====================================================================================
Preserves the original Years of Experience -> Salary script, upgraded with
relative pathlib path, full regression metrics, and graceful missing-CSV check.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Resolve dataset path relative to repository root
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = REPO_ROOT / "datasets" / "SE.csv"

if not DATA_PATH.exists():
    print(f"Dataset not found: {DATA_PATH}")
    print("This preserved script requires your original 'SE.csv' dataset.")
    print("Place 'SE.csv' inside the 'datasets/' folder and run again.")
    print("For a standalone runnable demo, run 'simple_linear_regression.py' in this folder.")
    sys.exit(0)

# 2. Load dataset
dataset = pd.read_csv(DATA_PATH)
X = dataset.iloc[:, 0:1]
y = dataset.iloc[:, 1]

# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=0
)

# 4. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluate on test data
y_pred = model.predict(X_test)
print(f"MAE      : {mean_absolute_error(y_test, y_pred):.2f}")
print(f"MSE      : {mean_squared_error(y_test, y_pred):.2f}")
print(f"RMSE     : {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
print(f"R2 Score : {r2_score(y_test, y_pred):.4f}")

# 6. Predict salary for 11 years of experience
new_experience = pd.DataFrame({X.columns[0]: [11]})
prediction = model.predict(new_experience)[0]
print(f"\nExperience: 11 years -> Predicted Salary: {prediction:.2f}")

# 7. Plot results
plt.figure(figsize=(8, 5))
plt.scatter(X_train, y_train, color="red", label="Training Data")
plt.scatter(X_test, y_test, color="green", marker="s", label="Testing Data")
order = np.argsort(X_train.iloc[:, 0].values)
plt.plot(
    X_train.iloc[order, 0],
    model.predict(X_train.iloc[order]),
    color="blue",
    label="Regression Line",
)
plt.title("Salary Prediction (Simple Linear Regression)")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
