"""
Multiple Linear Regression — Beginner-Friendly Implementation
=============================================================
Predicts diabetes disease progression using ALL 10 patient features
(age, sex, BMI, blood pressure, and 6 blood serum measurements).

Run directly in Spyder (F5) or via terminal:
    python multiple_linear_regression.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 2. Load the built-in Scikit-learn Diabetes dataset
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame.copy()

# 3. Understand the dataset
print("=== DATASET OVERVIEW ===")
print("Shape (rows, columns):", df.shape)
print("\nFirst 5 rows:")
print(df.head().round(3))
print("\nDataset info:")
df.info()
print("\nSummary statistics:")
print(df.describe().round(3))

# 4. Check data quality
print("\n=== DATA QUALITY CHECK ===")
print("Total missing values:", int(df.isnull().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

# 5. Exploratory Data Analysis (EDA): Feature correlations with target
correlations = df.corr(numeric_only=True)["target"].drop("target").sort_values(ascending=False)
print("\n=== CORRELATION WITH TARGET ===")
print(correlations.round(3))

# 6. Separate features (X) and target (y)
X = df.drop(columns=["target"])
y = df["target"]

# 7. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"\nTraining samples: {len(X_train)} | Testing samples: {len(X_test)}")

# 8. Build a leak-free Pipeline
# Scaling puts all 10 features on the same scale so we can fairly compare
# the size of their learned coefficients.
model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ]
)

# 9. Train the model
model.fit(X_train, y_train)

# 10. Make predictions on training and testing sets
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# 11. Evaluate performance (including Adjusted R-squared)
mae = mean_absolute_error(y_test, y_test_pred)
mse = mean_squared_error(y_test, y_test_pred)
rmse = np.sqrt(mse)
r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)

# Adjusted R-squared penalizes adding useless features:
# Adjusted R2 = 1 - (1 - R2) * (n - 1) / (n - p - 1)
n_test = len(y_test)
n_features = X_test.shape[1]
adjusted_r2 = 1 - (1 - r2_test) * (n_test - 1) / (n_test - n_features - 1)

print("\n=== MODEL EVALUATION ===")
print(f"Train R2 Score                  : {r2_train:.4f}")
print(f"Test  R2 Score                  : {r2_test:.4f}")
print(f"Test  Adjusted R2 Score         : {adjusted_r2:.4f}")
print(f"MAE  (Mean Absolute Error)      : {mae:.2f}")
print(f"MSE  (Mean Squared Error)       : {mse:.2f}")
print(f"RMSE (Root Mean Squared Error)  : {rmse:.2f}")

# 12. Interpret learned feature coefficients
coef_df = pd.DataFrame(
    {
        "Feature": X.columns,
        "Coefficient": model.named_steps["regressor"].coef_,
    }
).sort_values(by="Coefficient", key=abs, ascending=False)

print("\n=== LEARNED FEATURE COEFFICIENTS (STANDARDIZED) ===")
print(coef_df.to_string(index=False))
print(f"Intercept: {model.named_steps['regressor'].intercept_:.2f}")

# 13. Visualize Actual vs Predicted and Feature Coefficients
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left plot: Actual vs Predicted
axes[0].scatter(y_test, y_test_pred, color="teal", alpha=0.75)
min_val = min(y_test.min(), y_test_pred.min())
max_val = max(y_test.max(), y_test_pred.max())
axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction")
axes[0].set_title("Multiple Linear Regression: Actual vs Predicted")
axes[0].set_xlabel("Actual Disease Progression")
axes[0].set_ylabel("Predicted Disease Progression")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

# Right plot: Horizontal bar chart of coefficients
coef_sorted = coef_df.sort_values(by="Coefficient")
colors = ["crimson" if val < 0 else "steelblue" for val in coef_sorted["Coefficient"]]
axes[1].barh(coef_sorted["Feature"], coef_sorted["Coefficient"], color=colors)
axes[1].axvline(0, color="black", linewidth=1)
axes[1].set_title("Feature Impact (Standardized Coefficients)")
axes[1].set_xlabel("Coefficient Value")
axes[1].grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
