"""
Simple Linear Regression — Beginner-Friendly Implementation
===========================================================
Predicts diabetes disease progression using a single numeric feature (BMI)
from Scikit-learn's built-in Diabetes dataset.

Run directly in Spyder (F5) or via terminal:
    python simple_linear_regression.py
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

# 2. Load the built-in Scikit-learn Diabetes dataset (no internet needed)
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame.copy()

# 3. Understand the dataset
print("=== DATASET OVERVIEW ===")
print("Shape (rows, columns):", df.shape)
print("\nFirst 5 rows:")
print(df[["bmi", "target"]].head())
print("\nSummary statistics (BMI & Target):")
print(df[["bmi", "target"]].describe().round(3))

# 4. Check data quality (missing values, duplicates, data types)
print("\n=== DATA QUALITY CHECK ===")
print("Missing values:\n", df[["bmi", "target"]].isnull().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Data types:\n", df[["bmi", "target"]].dtypes)

# 5. Exploratory Data Analysis (EDA)
correlation = df["bmi"].corr(df["target"])
print(f"\nCorrelation between BMI and Disease Progression: {correlation:.4f}")

# 6. Separate the single feature (X) and target (y)
# Note: X must be a 2D DataFrame/array, while y is a 1D Series/array.
X = df[["bmi"]]
y = df["target"]

# 7. Split data into training (80%) and testing (20%) sets
# random_state=42 ensures we get the exact same split every time we run the file.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"\nTraining samples: {len(X_train)} | Testing samples: {len(X_test)}")

# 8. Build a leak-free Pipeline
# Scaling is optional for Simple Linear Regression, but using a Pipeline is
# a good habit so preprocessing is always fitted ONLY on training data.
model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ]
)

# 9. Train the model on training data ONLY
model.fit(X_train, y_train)

# 10. Make predictions on unseen test data
y_pred = model.predict(X_test)

# 11. Evaluate model performance
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n=== MODEL EVALUATION (TEST SET) ===")
print(f"MAE  (Mean Absolute Error)      : {mae:.2f}")
print(f"MSE  (Mean Squared Error)       : {mse:.2f}")
print(f"RMSE (Root Mean Squared Error)  : {rmse:.2f}")
print(f"R-squared (R2 Score)            : {r2:.4f}")

# 12. Interpret what the model learned
# For simple linear regression y = m * x_scaled + c:
slope = model.named_steps["regressor"].coef_[0]
intercept = model.named_steps["regressor"].intercept_
print("\n=== LEARNED EQUATION (USING SCALED BMI) ===")
print(f"Slope (m)     : {slope:.2f} (predicted increase per +1 std dev in BMI)")
print(f"Intercept (c) : {intercept:.2f} (predicted target at average BMI)")

# Example single prediction
sample_bmi = pd.DataFrame({"bmi": [0.05]})
sample_pred = model.predict(sample_bmi)[0]
print(f"\nExample prediction for standardized BMI = 0.05 -> {sample_pred:.2f}")

# 13. Visualize the regression line and residuals
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left plot: Actual test points vs. Best-fit line
sorted_idx = np.argsort(X_test["bmi"].values)
axes[0].scatter(X_test["bmi"], y_test, color="steelblue", alpha=0.7, label="Actual (Test)")
axes[0].plot(
    X_test["bmi"].values[sorted_idx],
    y_pred[sorted_idx],
    color="crimson",
    linewidth=2,
    label="Regression Line",
)
axes[0].set_title("Simple Linear Regression: BMI vs Disease Progression")
axes[0].set_xlabel("BMI (Centered & Scaled in Dataset)")
axes[0].set_ylabel("Disease Progression Target")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

# Right plot: Residuals (Actual - Predicted)
residuals = y_test - y_pred
axes[1].scatter(y_pred, residuals, color="darkorange", alpha=0.7)
axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
axes[1].set_title("Residual Plot (Checking Errors)")
axes[1].set_xlabel("Predicted Values")
axes[1].set_ylabel("Residuals (Actual - Predicted)")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
