"""
Polynomial Regression — Beginner-Friendly Implementation
========================================================
Demonstrates how Polynomial Regression fits curved (non-linear) patterns
and illustrates underfitting (degree 1) vs. good fit (degree 3) vs.
overfitting (degree 10) on synthetic non-linear teaching data.

Run directly in Spyder (F5) or via terminal:
    python polynomial_regression.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# 2. Generate a clean, reproducible synthetic non-linear dataset for teaching
# True relationship: y = 0.5 * x^3 - 2 * x^2 + 3 * x + 10 + random noise
rng = np.random.default_rng(42)
x_values = np.linspace(-3, 5, 120)
noise = rng.normal(loc=0.0, scale=4.0, size=len(x_values))
y_values = 0.5 * x_values**3 - 2.0 * x_values**2 + 3.0 * x_values + 10.0 + noise

df = pd.DataFrame({"X_Input": x_values, "Y_Target": y_values})

# 3. Understand the dataset
print("=== DATASET OVERVIEW (SYNTHETIC CURVED TEACHING DATA) ===")
print("Shape:", df.shape)
print(df.head().round(3))
print("\nSummary statistics:")
print(df.describe().round(3))

# 4. Check data quality
print("\nMissing values:", int(df.isnull().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

# 5. Separate feature and target
X = df[["X_Input"]]
y = df["Y_Target"]

# 6. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 7. Compare Polynomial Degrees: 1 (Underfit), 3 (Just Right), 10 (Overfit)
degrees = [1, 2, 3, 10]
results = []
fitted_models = {}

print("\n=== COMPARING POLYNOMIAL DEGREES ===")
for degree in degrees:
    # Build a leak-free Pipeline: PolynomialFeatures -> StandardScaler -> LinearRegression
    pipe = Pipeline(
        steps=[
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )
    pipe.fit(X_train, y_train)
    fitted_models[degree] = pipe

    y_train_pred = pipe.predict(X_train)
    y_test_pred = pipe.predict(X_test)

    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_rmse = np.sqrt(test_mse)

    results.append(
        {
            "Degree": degree,
            "Train_R2": round(train_r2, 4),
            "Test_R2": round(test_r2, 4),
            "Test_MAE": round(test_mae, 2),
            "Test_RMSE": round(test_rmse, 2),
        }
    )

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# 8. Detailed evaluation of the best model (Degree = 3)
best_model = fitted_models[3]
best_pred = best_model.predict(X_test)
print("\n=== BEST MODEL (DEGREE 3) DETAILED METRICS ===")
print(f"MAE  : {mean_absolute_error(y_test, best_pred):.2f}")
print(f"MSE  : {mean_squared_error(y_test, best_pred):.2f}")
print(f"RMSE : {np.sqrt(mean_squared_error(y_test, best_pred)):.2f}")
print(f"R2   : {r2_score(y_test, best_pred):.4f}")

# Example prediction
new_point = pd.DataFrame({"X_Input": [4.0]})
print(f"\nPredicted Y at X = 4.0 (Degree 3): {best_model.predict(new_point)[0]:.2f}")

# 9. Visualize Underfitting vs. Good Fit vs. Overfitting
x_curve = pd.DataFrame({"X_Input": np.linspace(x_values.min(), x_values.max(), 300)})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, deg, title in zip(
    axes,
    [1, 3, 10],
    [
        "Degree 1 (Underfitting / High Bias)",
        "Degree 3 (Good Fit / Balanced)",
        "Degree 10 (Overfitting Risk / High Variance)",
    ],
):
    model = fitted_models[deg]
    y_curve = model.predict(x_curve)
    ax.scatter(X_train, y_train, color="steelblue", alpha=0.5, label="Train")
    ax.scatter(X_test, y_test, color="darkorange", alpha=0.8, label="Test")
    ax.plot(x_curve["X_Input"], y_curve, color="crimson", linewidth=2, label=f"Degree {deg}")
    ax.set_title(title)
    ax.set_xlabel("X Input")
    ax.set_ylabel("Y Target")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()
