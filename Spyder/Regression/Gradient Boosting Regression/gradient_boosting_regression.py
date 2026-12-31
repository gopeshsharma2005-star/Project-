"""
Gradient Boosting Regression — Beginner-Friendly Implementation
===============================================================
Builds shallow Decision Trees sequentially, where each new tree learns to
correct the residual errors left behind by all previous trees.

Run directly in Spyder (F5) or via terminal:
    python gradient_boosting_regression.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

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

# 6. Train Gradient Boosting Regressor
# Small learning_rate + shallow trees (max_depth=3) helps prevent overfitting.
gbr_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    random_state=42,
)
gbr_model.fit(X_train, y_train)

# 7. Make predictions
y_train_pred = gbr_model.predict(X_train)
y_test_pred = gbr_model.predict(X_test)

# 8. Evaluate model
mae = mean_absolute_error(y_test, y_test_pred)
mse = mean_squared_error(y_test, y_test_pred)
rmse = np.sqrt(mse)
r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)
n_test, n_features = X_test.shape
adjusted_r2 = 1 - (1 - r2_test) * (n_test - 1) / (n_test - n_features - 1)

print("\n=== MODEL EVALUATION (GRADIENT BOOSTING REGRESSOR) ===")
print(f"Train R2 Score : {r2_train:.4f}")
print(f"Test  R2 Score : {r2_test:.4f}")
print(f"Adjusted R2    : {adjusted_r2:.4f}")
print(f"MAE            : {mae:.2f}")
print(f"MSE            : {mse:.2f}")
print(f"RMSE           : {rmse:.2f}")

# 9. Track staged RMSE across boosting iterations (shows overfitting behavior)
train_rmse_stage = [
    np.sqrt(mean_squared_error(y_train, pred))
    for pred in gbr_model.staged_predict(X_train)
]
test_rmse_stage = [
    np.sqrt(mean_squared_error(y_test, pred))
    for pred in gbr_model.staged_predict(X_test)
]
best_iter = int(np.argmin(test_rmse_stage)) + 1
print(f"\nLowest Test RMSE occurred at tree #{best_iter}: {min(test_rmse_stage):.2f}")

# 10. Feature importances
imp_df = pd.DataFrame(
    {"Feature": X.columns, "Importance": gbr_model.feature_importances_.round(4)}
).sort_values(by="Importance", ascending=False)
print("\n=== FEATURE IMPORTANCES ===")
print(imp_df.to_string(index=False))

# 11. Visualize Boosting Learning Curve and Feature Importances
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

stages = np.arange(1, len(train_rmse_stage) + 1)
axes[0].plot(stages, train_rmse_stage, label="Train RMSE", color="steelblue", linewidth=2)
axes[0].plot(stages, test_rmse_stage, label="Test RMSE", color="crimson", linewidth=2)
axes[0].axvline(best_iter, color="gray", linestyle="--", label=f"Best Iteration ({best_iter})")
axes[0].set_title("Boosting Progress: Train vs Test RMSE per Tree")
axes[0].set_xlabel("Number of Trees (Boosting Iterations)")
axes[0].set_ylabel("RMSE")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

imp_sorted = imp_df.sort_values(by="Importance")
axes[1].barh(imp_sorted["Feature"], imp_sorted["Importance"], color="darkorange")
axes[1].set_title("Gradient Boosting Feature Importances")
axes[1].set_xlabel("Relative Importance")
axes[1].grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
