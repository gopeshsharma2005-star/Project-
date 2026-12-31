"""
XGBoost Regression (Optional Dependency) — Beginner-Friendly Implementation
===========================================================================
Extreme Gradient Boosting (XGBoost) adds L1/L2 tree regularization, fast
histogram splitting, and built-in handling of missing values.

NOTE: `xgboost` is an OPTIONAL dependency (not installed by default).
To install it in your Anaconda environment, run:
    pip install xgboost

Run directly in Spyder (F5) or via terminal:
    python xgboost_regression.py
"""

# 1. Import core libraries
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 2. Safely check for the optional `xgboost` package
try:
    from xgboost import XGBRegressor
except ImportError:
    print("Optional dependency 'xgboost' is not installed in this Python environment.")
    print("To run XGBoost Regression, install it using:")
    print("    pip install xgboost")
    print("Or install all optional libraries from the repository root:")
    print("    pip install -r requirements-optional.txt")
    sys.exit(0)

# 3. Load the built-in Scikit-learn Diabetes dataset
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame.copy()

print("=== DATASET OVERVIEW ===")
print("Shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))

# 4. Separate features and target
X = df.drop(columns=["target"])
y = df["target"]

# 5. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 6. Create and train the XGBoost Regressor
# reg_alpha (L1) and reg_lambda (L2) help regularize leaf weights against overfitting.
xgb_model = XGBRegressor(
    n_estimators=120,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
)
xgb_model.fit(X_train, y_train)

# 7. Make predictions
y_pred = xgb_model.predict(X_test)

# 8. Evaluate performance
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
n_test, n_features = X_test.shape
adjusted_r2 = 1 - (1 - r2) * (n_test - 1) / (n_test - n_features - 1)

print("\n=== MODEL EVALUATION (XGBOOST REGRESSOR) ===")
print(f"MAE         : {mae:.2f}")
print(f"MSE         : {mse:.2f}")
print(f"RMSE        : {rmse:.2f}")
print(f"R2 Score    : {r2:.4f}")
print(f"Adjusted R2 : {adjusted_r2:.4f}")

# 9. Feature importances
imp_df = pd.DataFrame(
    {"Feature": X.columns, "Importance": xgb_model.feature_importances_.round(4)}
).sort_values(by="Importance", ascending=False)
print("\n=== FEATURE IMPORTANCES ===")
print(imp_df.to_string(index=False))

# 10. Visualize Actual vs Predicted and Feature Importances
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(y_test, y_pred, color="darkblue", alpha=0.75)
bounds = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[0].plot(bounds, bounds, "r--", linewidth=2, label="Perfect Prediction")
axes[0].set_title("XGBoost Regression: Actual vs Predicted")
axes[0].set_xlabel("Actual Target")
axes[0].set_ylabel("Predicted Target")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

imp_sorted = imp_df.sort_values(by="Importance")
axes[1].barh(imp_sorted["Feature"], imp_sorted["Importance"], color="royalblue")
axes[1].set_title("XGBoost Feature Importances")
axes[1].set_xlabel("Relative Importance")
axes[1].grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
