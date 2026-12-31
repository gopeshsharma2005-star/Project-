import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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

# Scale features and train Elastic Net (L1 + L2 regularization)
model = make_pipeline(
    StandardScaler(),
    ElasticNet(alpha=1.0, l1_ratio=0.9, max_iter=10000, random_state=42),
)
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Print results
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

# Show coefficients
enet = model.named_steps["elasticnet"]
coef_df = pd.DataFrame({"Feature": X.columns, "Coefficient": enet.coef_.round(3)})
print("\n", coef_df.to_string(index=False))

# Plot actual vs predicted
plt.scatter(y_test, y_pred, color="royalblue", alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.title("Elastic Net Regression: Actual vs Predicted")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.show()
