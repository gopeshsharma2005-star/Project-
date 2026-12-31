from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Load dataset from datasets folder
DATA_PATH = Path(__file__).resolve().parents[3] / "datasets" / "SE.csv"
if not DATA_PATH.exists():
    print("Dataset not found:", DATA_PATH)
    sys.exit(0)

dataset = pd.read_csv(DATA_PATH)
X = dataset[["YearsExperience"]]
y = dataset["Salary"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

model = make_pipeline(
    StandardScaler(),
    KNeighborsRegressor(n_neighbors=3, weights="distance"),
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

new_exp = pd.DataFrame({"YearsExperience": [1.8]})
print("Predicted Salary (1.8 yrs):", round(model.predict(new_exp)[0], 2))
