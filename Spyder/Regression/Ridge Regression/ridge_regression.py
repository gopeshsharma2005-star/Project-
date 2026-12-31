import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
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

# Scale features and train Ridge (L2 regularization)
model = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Print results
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

# Show regularized coefficients
ridge = model.named_steps["ridge"]
coef_df = pd.DataFrame({"Feature": X.columns, "Coefficient": ridge.coef_.round(2)})
print("\n", coef_df.to_string(index=False))

# Plot coefficients
plt.barh(coef_df["Feature"], coef_df["Coefficient"], color="steelblue")
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Ridge Regression Coefficients (alpha=50.0)")
plt.xlabel("Coefficient")
plt.show()
