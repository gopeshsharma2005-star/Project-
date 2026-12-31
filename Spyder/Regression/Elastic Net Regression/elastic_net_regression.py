"""
Elastic Net Regression (L1 + L2 Regularization) — Beginner-Friendly Implementation
==================================================================================
Combines Ridge (L2) and Lasso (L1) penalties to get both grouped coefficient
shrinkage and automatic feature selection.

Run directly in Spyder (F5) or via terminal:
    python elastic_net_regression.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

# 6. Compare combinations of alpha and l1_ratio
# l1_ratio = 0.0 -> pure Ridge (L2); l1_ratio = 1.0 -> pure Lasso (L1)
configs = [
    (0.1, 0.2),
    (0.1, 0.5),
    (0.1, 0.8),
    (0.5, 0.5),
    (1.0, 0.5),
    (1.0, 0.9),
]
rows = []
for alpha, l1_ratio in configs:
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "enet",
                ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000, random_state=42),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    coefs = pipe.named_steps["enet"].coef_
    rows.append(
        {
            "Alpha": alpha,
            "L1_Ratio": l1_ratio,
            "Active_Features": int(np.sum(np.abs(coefs) > 1e-6)),
            "Test_RMSE": round(np.sqrt(mean_squared_error(y_test, pred)), 2),
            "Test_R2": round(r2_score(y_test, pred), 4),
        }
    )

results_df = pd.DataFrame(rows)
print("\n=== ELASTIC NET HYPERPARAMETER COMPARISON ===")
print(results_df.to_string(index=False))

# 7. Fit best Elastic Net model
best_row = results_df.loc[results_df["Test_R2"].idxmax()]
best_alpha = float(best_row["Alpha"])
best_l1 = float(best_row["L1_Ratio"])

enet_model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        (
            "enet",
            ElasticNet(alpha=best_alpha, l1_ratio=best_l1, max_iter=10000, random_state=42),
        ),
    ]
)
enet_model.fit(X_train, y_train)
y_pred = enet_model.predict(X_test)

# 8. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
n_test, n_features = X_test.shape
adjusted_r2 = 1 - (1 - r2) * (n_test - 1) / (n_test - n_features - 1)

print(f"\n=== FINAL ELASTIC NET MODEL (alpha={best_alpha}, l1_ratio={best_l1}) ===")
print(f"MAE         : {mae:.2f}")
print(f"MSE         : {mse:.2f}")
print(f"RMSE        : {rmse:.2f}")
print(f"R2 Score    : {r2:.4f}")
print(f"Adjusted R2 : {adjusted_r2:.4f}")

# 9. Display learned coefficients
coef_df = pd.DataFrame(
    {
        "Feature": X.columns,
        "ElasticNet_Coef": enet_model.named_steps["enet"].coef_.round(3),
    }
).sort_values(by="ElasticNet_Coef")
print("\n=== LEARNED COEFFICIENTS ===")
print(coef_df.to_string(index=False))

# 10. Visualize Actual vs Predicted and Coefficients
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(y_test, y_pred, color="royalblue", alpha=0.75)
bounds = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[0].plot(bounds, bounds, "r--", linewidth=2, label="Perfect Prediction")
axes[0].set_title(f"Elastic Net (alpha={best_alpha}, l1_ratio={best_l1})")
axes[0].set_xlabel("Actual Target")
axes[0].set_ylabel("Predicted Target")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].barh(coef_df["Feature"], coef_df["ElasticNet_Coef"], color="teal")
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_title("Elastic Net Standardized Coefficients")
axes[1].set_xlabel("Coefficient Value")
axes[1].grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
