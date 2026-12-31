import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# Sample house dataset
dataset = pd.DataFrame(
    {
        "House_Size": [800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700],
        "House_Price": [32, 36, 40, 44, 48, 52, 56, 60, 64, 68],
    }
)

X = dataset[["House_Size"]]
y = dataset["House_Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Scale feature and train SVR
model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=100, epsilon=0.1))
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

new_house = pd.DataFrame({"House_Size": [1450]})
print("Predicted Price (1450 sq ft):", round(model.predict(new_house)[0], 2), "Lakhs")

x_line = pd.DataFrame({"House_Size": np.linspace(800, 1700, 150)})
plt.scatter(X_train, y_train, color="red", label="Train")
plt.scatter(X_test, y_test, color="green", label="Test")
plt.plot(x_line["House_Size"], model.predict(x_line), color="blue", label="SVR Fit")
plt.title("SVR House Price Prediction")
plt.xlabel("House Size (sq ft)")
plt.ylabel("House Price (Lakhs)")
plt.legend()
plt.show()
