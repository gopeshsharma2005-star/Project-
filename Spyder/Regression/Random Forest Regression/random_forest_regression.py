import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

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

# Create and train Random Forest Regressor
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=6,
    min_samples_leaf=4,
    oob_score=True,
    random_state=42,
)
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Print results
print("OOB R2 Score:", round(model.oob_score_, 4))
print("Test MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("Test RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("Test R2 Score:", round(r2_score(y_test, y_pred), 4))

# Show top feature importances
imp = pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_.round(3)})
print("\n", imp.sort_values(by="Importance", ascending=False).head(5).to_string(index=False))

# Plot actual vs predicted
plt.scatter(y_test, y_pred, color="seagreen", alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.title("Random Forest Regression: Actual vs Predicted")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.show()
