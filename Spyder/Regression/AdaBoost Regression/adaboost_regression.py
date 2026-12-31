"""
AdaBoost Regression — Beginner-Friendly Implementation
======================================================
Trains a sequence of weak regressors (shallow Decision Trees), increasing
the sampling weight on harder examples with larger prediction errors so
later trees focus more on fixing them.

Run directly in Spyder (F5) or via terminal:
    python adaboost_regression.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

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

# 6. Compare single weak tree vs AdaBoost Regressor
base_tree = DecisionTreeRegressor(max_depth=3, random_state=42)
base_tree.fit(X_train, y_train)
base_pred = base_tree.predict(X_test)

ada_model = AdaBoostRegressor(
    estimator=DecisionTreeRegressor(max_depth=3, random_state=42),
    n_estimators=100,
    learning_rate=0.5,
    loss="linear",
    random_state=42,
)
ada_model.fit(X_train, y_train)
y_pred = ada_model.predict(X_test)

# 7. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2_test = r2_score(y_test, y_pred)
r2_train = r2_score(y_train, ada_model.predict(X_train))
n_test, n_features = X_test.shape
adjusted_r2 = 1 - (1 - r2_test) * (n_test - 1) / (n_test - n_features - 1)

print("\n=== MODEL EVALUATION (ADABOOST REGRESSOR) ===")
print(f"Single Tree (depth=3) Test R2 : {r2_score(y_test, base_pred):.4f}")
print(f"AdaBoost Train R2             : {r2_train:.4f}")
print(f"AdaBoost Test  R2             : {r2_test:.4f}")
print(f"AdaBoost Adjusted R2          : {adjusted_r2:.4f}")
print(f"MAE                           : {mae:.2f}")
print(f"MSE                           : {mse:.2f}")
print(f"RMSE                          : {rmse:.2f}")

# 8. Feature importances
imp_df = pd.DataFrame(
    {"Feature": X.columns, "Importance": ada_model.feature_importances_.round(4)}
).sort_values(by="Importance", ascending=False)
print("\n=== FEATURE IMPORTANCES ===")
print(imp_df.to_string(index=False))

# 9. Visualize Actual vs Predicted and Feature Importances
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(y_test, y_pred, color="darkgoldenrod", alpha=0.75)
bounds = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[0].plot(bounds, bounds, "r--", linewidth=2, label="Perfect Prediction")
axes[0].set_title("AdaBoost Regression: Actual vs Predicted")
axes[0].set_xlabel("Actual Target")
axes[0].set_ylabel("Predicted Target")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

imp_sorted = imp_df.sort_values(by="Importance")
axes[1].barh(imp_sorted["Feature"], imp_sorted["Importance"], color="goldenrod")
axes[1].set_title("AdaBoost Feature Importances")
axes[1].set_xlabel("Relative Importance")
axes[1].grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
