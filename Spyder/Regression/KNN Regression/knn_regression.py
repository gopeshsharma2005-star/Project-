"""
K-Nearest Neighbors (KNN) Regression — Beginner-Friendly Implementation
=======================================================================
Predicts a target value by finding the K closest training examples (using
distance) and averaging their target values.

Run directly in Spyder (F5) or via terminal:
    python knn_regression.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 2. Load the built-in Scikit-learn Diabetes dataset
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame.copy()

# 3. Understand dataset & data quality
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

# 6. Compare different values of K (number of neighbors)
# Feature scaling is ESSENTIAL for KNN because it uses Euclidean distance!
k_values = [1, 3, 5, 7, 11, 15, 21, 31]
k_rows = []

for k in k_values:
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsRegressor(n_neighbors=k, weights="distance")),
        ]
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    k_rows.append(
        {
            "K": k,
            "Test_RMSE": round(np.sqrt(mean_squared_error(y_test, pred)), 2),
            "Test_R2": round(r2_score(y_test, pred), 4),
        }
    )

k_df = pd.DataFrame(k_rows)
print("\n=== CHOOSING K (NEIGHBOR COUNT VS TEST PERFORMANCE) ===")
print(k_df.to_string(index=False))

# 7. Fit final KNN model using the best K from above
best_k = int(k_df.loc[k_df["Test_R2"].idxmax(), "K"])
knn_model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("knn", KNeighborsRegressor(n_neighbors=best_k, weights="distance")),
    ]
)
knn_model.fit(X_train, y_train)
y_pred = knn_model.predict(X_test)

# 8. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
n_test, n_features = X_test.shape
adjusted_r2 = 1 - (1 - r2) * (n_test - 1) / (n_test - n_features - 1)

print(f"\n=== FINAL KNN REGRESSION MODEL (K={best_k}, weights='distance') ===")
print(f"MAE         : {mae:.2f}")
print(f"MSE         : {mse:.2f}")
print(f"RMSE        : {rmse:.2f}")
print(f"R2 Score    : {r2:.4f}")
print(f"Adjusted R2 : {adjusted_r2:.4f}")

# 9. Visualize K tuning curve and Actual vs Predicted
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(k_df["K"], k_df["Test_RMSE"], marker="o", color="darkorange", linewidth=2)
axes[0].axvline(best_k, color="crimson", linestyle="--", label=f"Best K = {best_k}")
axes[0].set_title("Effect of K on Test RMSE (Bias-Variance Tradeoff)")
axes[0].set_xlabel("Number of Neighbors (K)")
axes[0].set_ylabel("Test RMSE (Lower is Better)")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].scatter(y_test, y_pred, color="steelblue", alpha=0.75)
bounds = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[1].plot(bounds, bounds, "r--", linewidth=2, label="Perfect Prediction")
axes[1].set_title(f"KNN Regression (K={best_k}): Actual vs Predicted")
axes[1].set_xlabel("Actual Target")
axes[1].set_ylabel("Predicted Target")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
