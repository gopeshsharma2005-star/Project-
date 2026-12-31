"""
Support Vector Regression (SVR) — Beginner-Friendly Implementation
==================================================================
Fits a smooth function inside an epsilon-insensitive "tube" around the data,
using kernels (Linear, RBF, Polynomial) to handle both linear and curved patterns.

Run directly in Spyder (F5) or via terminal:
    python support_vector_regression.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# 2. Load the built-in Scikit-learn Diabetes dataset
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame.copy()

# 3. Understand dataset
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

# 6. Compare SVR Kernels and C values
# CRITICAL: Always scale features with StandardScaler before SVR!
configs = [
    ("linear", 1.0, 0.1),
    ("linear", 10.0, 0.1),
    ("rbf", 10.0, 0.1),
    ("rbf", 50.0, 0.1),
    ("poly", 10.0, 0.1),
]
rows = []
models = {}

for kernel, c_val, eps in configs:
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel=kernel, C=c_val, epsilon=eps)),
        ]
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    key = f"{kernel} (C={c_val})"
    models[key] = pipe
    rows.append(
        {
            "Config": key,
            "Support_Vectors": len(pipe.named_steps["svr"].support_),
            "Test_MAE": round(mean_absolute_error(y_test, pred), 2),
            "Test_RMSE": round(np.sqrt(mean_squared_error(y_test, pred)), 2),
            "Test_R2": round(r2_score(y_test, pred), 4),
        }
    )

comp_df = pd.DataFrame(rows)
print("\n=== SVR KERNEL & C COMPARISON ===")
print(comp_df.to_string(index=False))

# 7. Select best SVR configuration
best_config = comp_df.loc[comp_df["Test_R2"].idxmax(), "Config"]
best_model = models[best_config]
y_pred = best_model.predict(X_test)

# 8. Evaluate best SVR model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
n_test, n_features = X_test.shape
adjusted_r2 = 1 - (1 - r2) * (n_test - 1) / (n_test - n_features - 1)

print(f"\n=== FINAL SVR MODEL ({best_config}) ===")
print(f"MAE         : {mae:.2f}")
print(f"MSE         : {mse:.2f}")
print(f"RMSE        : {rmse:.2f}")
print(f"R2 Score    : {r2:.4f}")
print(f"Adjusted R2 : {adjusted_r2:.4f}")

# 9. Visualize Kernel Comparison and Actual vs Predicted
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].barh(comp_df["Config"], comp_df["Test_R2"], color="mediumpurple")
axes[0].set_title("SVR Kernel Comparison (Test R2 Score)")
axes[0].set_xlabel("R2 Score (Higher is Better)")
axes[0].grid(axis="x", linestyle="--", alpha=0.5)

axes[1].scatter(y_test, y_pred, color="darkcyan", alpha=0.75)
bounds = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[1].plot(bounds, bounds, "r--", linewidth=2, label="Perfect Prediction")
axes[1].set_title(f"Best SVR ({best_config}): Actual vs Predicted")
axes[1].set_xlabel("Actual Target")
axes[1].set_ylabel("Predicted Target")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
