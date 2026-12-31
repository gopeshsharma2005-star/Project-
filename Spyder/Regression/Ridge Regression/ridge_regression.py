"""
Ridge Regression (L2 Regularization) — Beginner-Friendly Implementation
=======================================================================
Uses L2 regularization to shrink large coefficients and reduce overfitting
when features are correlated (multicollinearity).

Run directly in Spyder (F5) or via terminal:
    python ridge_regression.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 2. Load the built-in Scikit-learn Diabetes dataset
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame.copy()

# 3. Understand the dataset
print("=== DATASET OVERVIEW ===")
print("Shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

# 4. Separate features and target
X = df.drop(columns=["target"])
y = df["target"]

# 5. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 6. Compare standard Linear Regression with Ridge across multiple alpha values
# Note: StandardScaler is CRITICAL for Ridge because the L2 penalty depends on
# the scale of the coefficients!
alphas = [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]
alpha_results = []

for alpha in alphas:
    ridge_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )
    ridge_pipe.fit(X_train, y_train)
    pred = ridge_pipe.predict(X_test)
    alpha_results.append(
        {
            "Alpha": alpha,
            "Test_RMSE": round(np.sqrt(mean_squared_error(y_test, pred)), 2),
            "Test_R2": round(r2_score(y_test, pred), 4),
            "Max_Abs_Coef": round(np.max(np.abs(ridge_pipe.named_steps["ridge"].coef_)), 2),
        }
    )

print("\n=== RIDGE PERFORMANCE ACROSS ALPHA VALUES ===")
alpha_df = pd.DataFrame(alpha_results)
print(alpha_df.to_string(index=False))

# 7. Train final Ridge model (best alpha from table) and compare with plain OLS
best_alpha = float(alpha_df.loc[alpha_df["Test_R2"].idxmax(), "Alpha"])

ols_model = Pipeline([("scaler", StandardScaler()), ("ols", LinearRegression())])
ridge_model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=best_alpha))])

ols_model.fit(X_train, y_train)
ridge_model.fit(X_train, y_train)

y_pred_ridge = ridge_model.predict(X_test)
y_pred_ols = ols_model.predict(X_test)

# 8. Evaluate final Ridge model
mae = mean_absolute_error(y_test, y_pred_ridge)
mse = mean_squared_error(y_test, y_pred_ridge)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred_ridge)
n_test, n_features = X_test.shape
adjusted_r2 = 1 - (1 - r2) * (n_test - 1) / (n_test - n_features - 1)

print(f"\n=== FINAL RIDGE MODEL (alpha={best_alpha}) ===")
print(f"MAE         : {mae:.2f}")
print(f"MSE         : {mse:.2f}")
print(f"RMSE        : {rmse:.2f}")
print(f"R2 Score    : {r2:.4f} (OLS baseline R2: {r2_score(y_test, y_pred_ols):.4f})")
print(f"Adjusted R2 : {adjusted_r2:.4f}")

# 9. Compare coefficients: OLS vs Ridge
coef_compare = pd.DataFrame(
    {
        "Feature": X.columns,
        "OLS_Coef": ols_model.named_steps["ols"].coef_.round(2),
        f"Ridge_a{best_alpha}_Coef": ridge_model.named_steps["ridge"].coef_.round(2),
    }
)
print("\n=== COEFFICIENT SHRINKAGE: OLS VS RIDGE ===")
print(coef_compare.to_string(index=False))

# 10. Visualize Coefficient Shrinkage and Alpha Tuning
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

x_pos = np.arange(len(X.columns))
width = 0.35
axes[0].bar(x_pos - width / 2, coef_compare["OLS_Coef"], width, label="OLS (No Penalty)", color="gray")
axes[0].bar(
    x_pos + width / 2,
    coef_compare[f"Ridge_a{best_alpha}_Coef"],
    width,
    label=f"Ridge (alpha={best_alpha})",
    color="steelblue",
)
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(X.columns, rotation=45)
axes[0].set_title("How Ridge Shrinks Correlated Coefficients")
axes[0].set_ylabel("Standardized Coefficient")
axes[0].legend()
axes[0].grid(axis="y", linestyle="--", alpha=0.5)

axes[1].plot(alpha_df["Alpha"], alpha_df["Test_RMSE"], marker="o", color="crimson", linewidth=2)
axes[1].set_xscale("log")
axes[1].set_title("Ridge Validation Curve: Alpha vs Test RMSE")
axes[1].set_xlabel("Alpha (Log Scale)")
axes[1].set_ylabel("Test RMSE (Lower is Better)")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
