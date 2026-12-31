"""
Decision Tree Regression — Beginner-Friendly Implementation
===========================================================
Learns step-by-step if/else splitting rules to predict continuous numbers
and demonstrates how `max_depth` controls overfitting vs. underfitting.

Run directly in Spyder (F5) or via terminal:
    python decision_tree_regression.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree

# 2. Load the built-in Scikit-learn Diabetes dataset
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame.copy()

# 3. Understand the dataset
print("=== DATASET OVERVIEW ===")
print("Shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))

# 4. Separate features and target
# Note: Decision Trees do NOT require feature scaling because splits only
# care about the order of values, not their distance.
X = df.drop(columns=["target"])
y = df["target"]

# 5. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 6. Compare tree depths to observe overfitting!
depths = [2, 3, 4, 6, None]
depth_rows = []
for depth in depths:
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=5, random_state=42)
    tree.fit(X_train, y_train)
    train_r2 = r2_score(y_train, tree.predict(X_train))
    test_pred = tree.predict(X_test)
    test_r2 = r2_score(y_test, test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
    depth_rows.append(
        {
            "max_depth": str(depth),
            "Train_R2": round(train_r2, 4),
            "Test_R2": round(test_r2, 4),
            "Test_RMSE": round(test_rmse, 2),
        }
    )

depth_df = pd.DataFrame(depth_rows)
print("\n=== TREE DEPTH VS OVERFITTING ===")
print(depth_df.to_string(index=False))

# 7. Train final pruned Decision Tree Regressor
# max_depth=3 keeps the tree simple, readable, and prevents memorizing noise.
best_tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=10, random_state=42)
best_tree.fit(X_train, y_train)
y_pred = best_tree.predict(X_test)

# 8. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n=== FINAL DECISION TREE REGRESSOR (max_depth=3, min_samples_leaf=10) ===")
print(f"Train R2 : {r2_score(y_train, best_tree.predict(X_train)):.4f}")
print(f"Test  R2 : {r2:.4f}")
print(f"MAE      : {mae:.2f}")
print(f"MSE      : {mse:.2f}")
print(f"RMSE     : {rmse:.2f}")

# 9. Feature importances
importance_df = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": best_tree.feature_importances_.round(4),
    }
).sort_values(by="Importance", ascending=False)
print("\n=== FEATURE IMPORTANCES ===")
print(importance_df.to_string(index=False))

# 10. Visualize the Decision Tree structure and Feature Importances
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [2, 1]})

plot_tree(
    best_tree,
    feature_names=list(X.columns),
    filled=True,
    rounded=True,
    fontsize=8,
    ax=axes[0],
)
axes[0].set_title("Learned Decision Tree (max_depth=3)")

top_imp = importance_df[importance_df["Importance"] > 0].sort_values(by="Importance")
axes[1].barh(top_imp["Feature"], top_imp["Importance"], color="forestgreen")
axes[1].set_title("Active Feature Importances")
axes[1].set_xlabel("Importance Score")
axes[1].grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
