import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# Sample house price dataset
dataset = pd.DataFrame(
    {
        "House_Size": [800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700],
        "House_Price": [32, 36, 40, 44, 48, 52, 56, 60, 64, 68],
    }
)

X = dataset[["House_Size"]]
y = dataset["House_Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=0)

# Train Simple Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print("Slope:", round(model.coef_[0], 4))
print("Intercept:", round(model.intercept_, 4))
print("MAE:", round(mean_absolute_error(y_test, y_pred), 4))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

# Predict for a 2200 sq ft house
new_house = pd.DataFrame({"House_Size": [2200]})
print("Predicted Price (2200 sq ft):", round(model.predict(new_house)[0], 2), "Lakhs")

# Plot regression line
x_line = pd.DataFrame({"House_Size": np.linspace(800, 1700, 100)})
plt.scatter(X_train, y_train, color="red", label="Train")
plt.scatter(X_test, y_test, color="green", label="Test")
plt.plot(x_line, model.predict(x_line), color="blue", label="Regression Line")
plt.title("House Price Prediction")
plt.xlabel("House Size (sq ft)")
plt.ylabel("House Price (Lakhs)")
plt.legend()
plt.show()
