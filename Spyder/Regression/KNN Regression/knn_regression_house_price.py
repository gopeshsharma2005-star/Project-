"""
KNN Regression — House Price Practice Script (Preserved Original)
=================================================================
Preserves the original House Price KNN script, fixing the comment mismatch
(house size 1450) and adding a visualization.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Original inline practice dataset
dataset = pd.DataFrame(
    {
        "House_Size": [800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700],
        "House_Price": [32, 36, 40, 44, 48, 52, 56, 60, 64, 68],
    }
)
print("Dataset:")
print(dataset)

# 2. Separate feature and target
X = dataset[["House_Size"]]
y = dataset["House_Price"]

# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=5
)

# 4. Build scaling + KNN pipeline
model = make_pipeline(
    StandardScaler(),
    KNeighborsRegressor(n_neighbors=3, weights="distance"),
)
model.fit(X_train, y_train)

# 5. Evaluate on test data
y_pred = model.predict(X_test)
print("\nMAE      :", round(mean_absolute_error(y_test, y_pred), 4))
print("MSE      :", round(mean_squared_error(y_test, y_pred), 4))
print("RMSE     :", round(np.sqrt(mean_squared_error(y_test, y_pred)), 4))
print("R2 Score :", round(r2_score(y_test, y_pred), 4))

# 6. Predict price for a 1450 sq ft house
new_data = pd.DataFrame({"House_Size": [1450]})
prediction = model.predict(new_data)[0]
print(f"\nHouse Size: 1450 sq ft -> Predicted House Price: {prediction:.2f} Lakhs")

# 7. Visualize KNN prediction curve
x_grid = pd.DataFrame({"House_Size": np.linspace(800, 1700, 200)})
plt.figure(figsize=(8, 5))
plt.scatter(X_train, y_train, color="red", label="Training Data")
plt.scatter(X_test, y_test, color="green", marker="s", s=70, label="Testing Data")
plt.plot(x_grid["House_Size"], model.predict(x_grid), color="blue", label="KNN Prediction (K=3)")
plt.title("KNN Regression — House Price Practice Demo")
plt.xlabel("House Size (sq ft)")
plt.ylabel("House Price (Lakhs)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
