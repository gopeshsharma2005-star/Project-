"""
Random Forest Regression — Beginner-Friendly Implementation
===========================================================
Combines many Decision Trees trained on random subsets of data and features
(Bagging) to produce smoother, more accurate, lower-variance predictions.

Run directly in Spyder (F5) or via terminal:
    python random_forest_regression.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 2. Load the built-in Scikit-learn Diabetes dataset
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame.copy()

# 3. Understand dataset & data quality
print("=== DATASET OVERVIEW ===")
print("Shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))

# 4. Separate features and target
# Tree ensembles do not require feature scaling.
X = df.drop(columns=["target"])
y = df["target"]

# 5. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 6. Train Random Forest Regressor
# oob_score=True uses the "out-of-bag" rows left out of each bootstrap sample
# as a built-in validation estimate!
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=6,
    min_samples_leaf=4,
    oob_score=True,
    random_state=42,
    n_jobs=-1,
)
rf_model.fit(X_train, y_train)

# 7. Make predictions
y_train_pred = rf_model.predict(X_train)
y_test_pred = rf_model.predict(X_test)

# 8. Evaluate performance
mae = mean_absolute_error(y_test, y_test_pred)
mse = mean_squared_error(y_test, y_test_pred)
rmse = np.sqrt(mse)
r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)
n_test, n_features = X_test.shape
adjusted_r2 = 1 - (1 - r2_test) * (n_test - 1) / (n_test - n_features - 1)

print("\n=== MODEL EVALUATION (RANDOM FOREST REGRESSOR) ===")
print(f"Train R2 Score          : {r2_train:.4f}")
print(f"Out-of-Bag (OOB) R2     : {rf_model.oob_score_:.4f}")
print(f"Test  R2 Score          : {r2_test:.4f}")
print(f"Test  Adjusted R2       : {adjusted_r2:.4f}")
print(f"MAE                     : {mae:.2f}")
print(f"MSE                     : {mse:.2f}")
print(f"RMSE                    : {rmse:.2f}")

# 9. Feature importances across all 200 trees
imp_df = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": rf_model.feature_importances_.round(4),
    }
).sort_values(by="Importance", ascending=False)
print("\n=== FEATURE IMPORTANCES ===")
print(imp_df.to_string(index=False))

# 10. Visualize Actual vs Predicted and Feature Importances
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(y_test, y_test_pred, color="seagreen", alpha=0.75)
bounds = [min(y_test.min(), y_test_pred.min()), max(y_test.max(), y_test_pred.max())]
axes[0].plot(bounds, bounds, "r--", linewidth=2, label="Perfect Prediction")
axes[0].set_title("Random Forest Regression: Actual vs Predicted")
axes[0].set_xlabel("Actual Target")
axes[0].set_ylabel("Predicted Target")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

imp_sorted = imp_df.sort_values(by="Importance")
axes[1].barh(imp_sorted["Feature"], imp_sorted["Importance"], color="steelblue")
axes[1].set_title("Random Forest Feature Importances")
axes[1].set_xlabel("Relative Importance")
axes[1].grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
