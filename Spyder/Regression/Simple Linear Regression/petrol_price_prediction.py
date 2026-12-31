"""
Simple Linear Regression — Petrol Price Practice Script (Preserved Original)
============================================================================
Preserves the original Crude Oil -> Petrol Price script, fixed to:
- Use a relative pathlib path instead of C:\\Users\\gopes\\...
- Prevent data leakage by fitting SimpleImputer inside a Pipeline on X_train ONLY
- Compute MAE, MSE, RMSE, and R2 evaluation metrics
- Handle missing local CSV cleanly without crashing with an unexplained traceback
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# 1. Resolve dataset path relative to repository root
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = REPO_ROOT / "datasets" / "Petrol_Price_1_Year_Dataset.csv"

if not DATA_PATH.exists():
    print(f"Dataset not found: {DATA_PATH}")
    print("This preserved script requires your original 'Petrol_Price_1_Year_Dataset.csv'.")
    print("Place the CSV inside the 'datasets/' folder and run again.")
    print("For a standalone runnable demo, run 'simple_linear_regression.py' in this folder.")
    sys.exit(0)

# 2. Load dataset
dataset = pd.read_csv(DATA_PATH)
X = dataset.iloc[:, 1:2]
y = dataset.iloc[:, -1]

# Drop rows where the target itself is missing
valid_mask = y.notna()
X = X.loc[valid_mask]
y = y.loc[valid_mask]

# 3. Split FIRST to prevent data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=0
)

# 4. Fit SimpleImputer + LinearRegression inside a Pipeline (training data ONLY)
model = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("regressor", LinearRegression()),
    ]
)
model.fit(X_train, y_train)

# 5. Evaluate on unseen test data
y_pred = model.predict(X_test)
print(f"MAE      : {mean_absolute_error(y_test, y_pred):.4f}")
print(f"MSE      : {mean_squared_error(y_test, y_pred):.4f}")
print(f"RMSE     : {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
print(f"R2 Score : {r2_score(y_test, y_pred):.4f}")

# 6. Predict for crude oil price = 100 USD
new_price = pd.DataFrame({X.columns[0]: [100]})
prediction = model.predict(new_price)[0]
print(f"Predicted Petrol Price (Crude Oil = 100 USD): {prediction:.2f} Rupees")

# 7. Plot training data and regression line
plt.figure(figsize=(8, 5))
plt.scatter(X_train, y_train, color="red", label="Training Data")
order = np.argsort(X_train.iloc[:, 0].values)
plt.plot(
    X_train.iloc[order, 0],
    model.predict(X_train.iloc[order]),
    color="blue",
    label="Regression Line",
)
plt.title("Petrol Price Prediction (Simple Linear Regression)")
plt.xlabel("Crude Oil Price (USD)")
plt.ylabel("Petrol Price (Rupees)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
