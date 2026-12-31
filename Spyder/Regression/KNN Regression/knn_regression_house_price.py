import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Sample house dataset
dataset = pd.DataFrame(
    {
        "House_Size": [800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700],
        "House_Price": [32, 36, 40, 44, 48, 52, 56, 60, 64, 68],
    }
)

X = dataset[["House_Size"]]
y = dataset["House_Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=5)

# Scale feature and train KNN Regressor
model = make_pipeline(
    StandardScaler(),
    KNeighborsRegressor(n_neighbors=3, weights="distance"),
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

new_house = pd.DataFrame({"House_Size": [1450]})
print("Predicted Price (1450 sq ft):", round(model.predict(new_house)[0], 2), "Lakhs")
