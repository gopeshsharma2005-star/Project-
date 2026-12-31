"""
Lasso Regression (L1 Regularization) — Beginner-Friendly Implementation
=======================================================================
Uses L1 regularization to shrink less important feature coefficients
all the way to EXACTLY ZERO, performing automatic feature selection.

Run directly in Spyder (F5) or via terminal:
    python lasso_regression.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 2. Load the built-in Scikit-learn Diabetes dataset
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame.copy()

# 3. Understand dataset & check quality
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

# 6. Test different alpha values to observe feature selection (zeroed weights)
alphas = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
rows = []

for alpha in alphas:
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("lasso", Lasso(alpha=alpha, max_iter=10000, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    coefs = pipe.named_steps["lasso"].coef_
    non_zero = int(np.sum(np.abs(coefs) > 1e-6))

    rows.append(
        {
            "Alpha": alpha,
            "Active_Features": non_zero,
            "Zeroed_Features": len(coefs) - non_zero,
            "Test_RMSE": round(np.sqrt(mean_squared_error(y_test, pred)), 2),
            "Test_R2": round(r2_score(y_test, pred), 4),
        }
    )

alpha_df = pd.DataFrame(rows)
print("\n=== LASSO PERFORMANCE & FEATURE SELECTION BY ALPHA ===")
print(alpha_df.to_string(index=False))

# 7. Fit final Lasso model using best alpha
best_alpha = float(alpha_df.loc[alpha_df["Test_R2"].idxmax(), "Alpha"])
lasso_model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("lasso", Lasso(alpha=best_alpha, max_iter=10000, random_state=42)),
    ]
)
lasso_model.fit(X_train, y_train)
y_pred = lasso_model.predict(X_test)

# 8. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
n_test, n_features = X_test.shape
adjusted_r2 = 1 - (1 - r2) * (n_test - 1) / (n_test - n_features - 1)

print(f"\n=== FINAL LASSO MODEL (alpha={best_alpha}) ===")
print(f"MAE         : {mae:.2f}")
print(f"MSE         : {mse:.2f}")
print(f"RMSE        : {rmse:.2f}")
print(f"R2 Score    : {r2:.4f}")
print(f"Adjusted R2 : {adjusted_r2:.4f}")

# 9. Inspect selected vs dropped features
coef_df = pd.DataFrame(
    {
        "Feature": X.columns,
        "Lasso_Coef": lasso_model.named_steps["lasso"].coef_.round(3),
    }
)
coef_df["Status"] = np.where(coef_df["Lasso_Coef"].abs() > 1e-6, "Kept", "Dropped (0)")
print("\n=== FEATURE SELECTION RESULT ===")
print(coef_df.to_string(index=False))

# 10. Visualize Coefficients and Sparsity vs Alpha
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

colors = ["gray" if val == 0 else "seagreen" for val in coef_df["Lasso_Coef"]]
axes[0].barh(coef_df["Feature"], coef_df["Lasso_Coef"], color=colors)
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set_title(f"Lasso Coefficients (alpha={best_alpha}) — Zeroed Features Dropped")
axes[0].set_xlabel("Coefficient Value")
axes[0].grid(axis="x", linestyle="--", alpha=0.5)

axes[1].plot(alpha_df["Alpha"], alpha_df["Active_Features"], marker="s", color="purple", linewidth=2)
axes[1].set_title("Number of Active Features vs Alpha")
axes[1].set_xlabel("Alpha (Penalty Strength)")
axes[1].set_ylabel("Non-Zero Features Remaining")
axes[1].set_ylim(0, len(X.columns) + 1)
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
