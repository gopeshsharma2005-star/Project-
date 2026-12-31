"""
Simple Linear Regression — House Price Practice Script (Preserved Original)
===========================================================================
Preserves the original House Size -> House Price learning exercise, upgraded
with proper regression metrics (MAE, MSE, RMSE, R2), DataFrame prediction
inputs (avoiding feature-name warnings), and clear comments.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Original inline practice dataset
dataset = pd.DataFrame(
    {
        "House_Size": [800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700],
        "House_Price": [32, 36, 40, 44, 48, 52, 56, 60, 64, 68],
    }
)

print("Dataset:")
print(dataset)

# 2. Separate feature (X) and target (y)
X = dataset[["House_Size"]]
y = dataset["House_Price"]

# 3. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=0
)

# 4. Train the Simple Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predict on test data and evaluate
y_pred = model.predict(X_test)

print("\nActual Prices    :", y_test.tolist())
print("Predicted Prices :", np.round(y_pred, 2).tolist())
print(f"Intercept (c)    : {model.intercept_:.4f}")
print(f"Slope (m)        : {model.coef_[0]:.4f}")
print(f"MAE              : {mean_absolute_error(y_test, y_pred):.4f}")
print(f"MSE              : {mean_squared_error(y_test, y_pred):.4f}")
print(f"RMSE             : {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
print(f"R2 Score         : {r2_score(y_test, y_pred):.4f}")

# 6. Predict price for a new 2200 sq ft house
new_house = pd.DataFrame({"House_Size": [2200]})
prediction = model.predict(new_house)[0]
print(f"\nPredicted House Price for 2200 sq ft = {prediction:.2f} Lakhs")

# 7. Visualize training points, test points, and fitted line
plt.figure(figsize=(8, 5))
plt.scatter(X_train, y_train, color="red", label="Training Data")
plt.scatter(X_test, y_test, color="green", marker="s", s=70, label="Testing Data")
x_line = pd.DataFrame({"House_Size": np.linspace(X["House_Size"].min(), X["House_Size"].max(), 100)})
plt.plot(x_line, model.predict(x_line), color="blue", label="Regression Line")
plt.title("House Price Prediction Using Simple Linear Regression")
plt.xlabel("House Size (sq ft)")
plt.ylabel("House Price (Lakhs)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
