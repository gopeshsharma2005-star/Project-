"""
SVR — House Price Practice Script (Preserved & Fixed Original)
==============================================================
Preserves the original House Price SVR exercise, fixing three important bugs:
1. Added StandardScaler inside a Pipeline (SVR relies heavily on feature scaling!).
2. Added train/test split and regression evaluation metrics.
3. Fixed the prediction input from 85 (crude oil value) to 1450 sq ft!
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# 1. Original inline practice dataset
dataset = pd.DataFrame(
    {
        "House_Size": [800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700],
        "House_Price": [32, 36, 40, 44, 48, 52, 56, 60, 64, 68],
    }
)
print("Dataset:")
print(dataset)

X = dataset[["House_Size"]]
y = dataset["House_Price"]

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 3. Build leak-free scaled SVR pipeline
# Using kernel='rbf' with C=100 on scaled X fits this smooth relationship well.
regressor = make_pipeline(
    StandardScaler(),
    SVR(kernel="rbf", C=100, epsilon=0.1),
)
regressor.fit(X_train, y_train)

# 4. Evaluate on test set
y_pred = regressor.predict(X_test)
print("\nMAE      :", round(mean_absolute_error(y_test, y_pred), 4))
print("RMSE     :", round(np.sqrt(mean_squared_error(y_test, y_pred)), 4))
print("R2 Score :", round(r2_score(y_test, y_pred), 4))

# 5. Predict for a valid house size (1450 sq ft)
new_house = pd.DataFrame({"House_Size": [1450]})
pred_price = regressor.predict(new_house)[0]
print(f"\nPredicted House Price for 1450 sq ft: {pred_price:.2f} Lakhs")

# 6. Visualize smooth SVR curve
x_grid = pd.DataFrame({"House_Size": np.linspace(800, 1700, 200)})
plt.figure(figsize=(8, 5))
plt.scatter(X_train, y_train, color="red", label="Training Data")
plt.scatter(X_test, y_test, color="green", marker="s", s=70, label="Testing Data")
plt.plot(x_grid["House_Size"], regressor.predict(x_grid), color="blue", label="Scaled SVR (RBF)")
plt.xlabel("House Size (sq ft)")
plt.ylabel("House Price (Lakhs)")
plt.title("SVR House Price Prediction (With StandardScaler)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
