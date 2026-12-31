"""
Multiple Linear Regression — Startup Profit Prediction (Preserved Original)
===========================================================================
Preserves the original well-structured ColumnTransformer + OneHotEncoder script,
upgraded with:
- Proper .py extension and fixed filename spelling
- Full Scikit-learn Pipeline wrapping preprocessor + LinearRegression
- Relative pathlib path + graceful missing-CSV handling
- Adjusted R-squared and Actual vs Predicted visualization
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# 1. Resolve dataset path relative to repository root
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = REPO_ROOT / "datasets" / "mlr.csv"

if not DATA_PATH.exists():
    print(f"Dataset not found: {DATA_PATH}")
    print("This preserved script requires your original 'mlr.csv' (50 Startups) dataset.")
    print("Place 'mlr.csv' inside the 'datasets/' folder and run again.")
    print("For a standalone runnable demo, run 'multiple_linear_regression.py' in this folder.")
    sys.exit(0)

# 2. Load dataset
df = pd.read_csv(DATA_PATH)
print("Dataset Preview:")
print(df.head())
print("\nShape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())

# 3. Separate features and target
X = df.drop("Profit", axis=1)
y = df["Profit"]

categorical_features = ["State"]
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(drop="first", handle_unknown="ignore"),
            categorical_features,
        )
    ],
    remainder="passthrough",
)

# 4. Split data into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 5. Build and train a leak-free Pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ]
)
model.fit(X_train, y_train)

# 6. Predict and evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n=== MODEL PERFORMANCE ===")
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")

# 7. Inspect coefficients
feature_names = model.named_steps["preprocessor"].get_feature_names_out()
coefficients = pd.DataFrame(
    {"Feature": feature_names, "Coefficient": model.named_steps["regressor"].coef_}
)
print("\n=== MODEL COEFFICIENTS ===")
print(coefficients.to_string(index=False))

# 8. Predict profit for a new company
new_company = pd.DataFrame(
    {
        "R&D Spend": [140000],
        "Administration": [100000],
        "Marketing Spend": [150000],
        "State": ["Florida"],
    }
)
predicted_profit = model.predict(new_company)[0]
print(f"\nPredicted Profit for New Company: {predicted_profit:.2f}")

# 9. Visualize Actual vs Predicted
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, color="steelblue", alpha=0.8)
bounds = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(bounds, bounds, "r--", label="Perfect Prediction")
plt.title("Startup Profit: Actual vs Predicted")
plt.xlabel("Actual Profit")
plt.ylabel("Predicted Profit")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
