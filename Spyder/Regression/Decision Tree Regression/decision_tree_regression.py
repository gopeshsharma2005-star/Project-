import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree

# Load dataset
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame

# Select features and target
X = df.drop(columns=["target"])
y = df["target"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Create and train Decision Tree Regressor
model = DecisionTreeRegressor(max_depth=3, min_samples_leaf=10, random_state=42)
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Print results
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

# Feature importances
imp = pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_.round(3)})
print("\n", imp[imp["Importance"] > 0].to_string(index=False))

# Plot the tree
plt.figure(figsize=(12, 6))
plot_tree(model, feature_names=list(X.columns), filled=True, rounded=True, fontsize=8)
plt.title("Decision Tree Regression (max_depth=3)")
plt.show()
