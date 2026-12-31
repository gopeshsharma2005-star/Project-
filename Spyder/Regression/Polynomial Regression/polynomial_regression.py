import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Create non-linear curve data
rng = np.random.default_rng(42)
x = np.linspace(-3, 5, 120)
y = 0.5 * x**3 - 2.0 * x**2 + 3.0 * x + 10.0 + rng.normal(0, 4.0, len(x))
df = pd.DataFrame({"X": x, "Y": y})

# Separate feature and target
X = df[["X"]]
y = df["Y"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Polynomial transformation (degree 3) + Linear Regression
model = make_pipeline(
    PolynomialFeatures(degree=3, include_bias=False),
    StandardScaler(),
    LinearRegression(),
)
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Print results
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))
print("Prediction at X=4.0:", round(model.predict(pd.DataFrame({"X": [4.0]}))[0], 2))

# Plot curve
x_line = pd.DataFrame({"X": np.linspace(x.min(), x.max(), 200)})
plt.scatter(X_test, y_test, color="steelblue", label="Test Data")
plt.plot(x_line["X"], model.predict(x_line), color="red", label="Degree 3 Fit")
plt.title("Polynomial Regression (Degree 3)")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.show()
