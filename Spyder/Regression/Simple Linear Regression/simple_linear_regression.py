import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Load dataset
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame

# Select single feature (BMI) and target
X = df[["bmi"]]
y = df["target"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Create and train model
model = make_pipeline(StandardScaler(), LinearRegression())
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Print results
reg = model.named_steps["linearregression"]
print("Slope (m):", round(reg.coef_[0], 2))
print("Intercept (c):", round(reg.intercept_, 2))
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

# Predict for a sample BMI value
sample = pd.DataFrame({"bmi": [0.05]})
print("Sample Prediction (bmi=0.05):", round(model.predict(sample)[0], 2))

# Plot actual data and regression line
order = np.argsort(X_test["bmi"].values)
plt.scatter(X_test["bmi"], y_test, color="steelblue", label="Actual")
plt.plot(X_test["bmi"].values[order], y_pred[order], color="red", label="Predicted")
plt.title("Simple Linear Regression (BMI vs Disease Progression)")
plt.xlabel("BMI")
plt.ylabel("Target")
plt.legend()
plt.show()
