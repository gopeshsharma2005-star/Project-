from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

# Load dataset from datasets folder
DATA_PATH = Path(__file__).resolve().parents[3] / "datasets" / "mlr.csv"
if not DATA_PATH.exists():
    print("Dataset not found:", DATA_PATH)
    sys.exit(0)

df = pd.read_csv(DATA_PATH)
X = df.drop("Profit", axis=1)
y = df["Profit"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Encode categorical State column and fit Multiple Linear Regression
preprocessor = ColumnTransformer(
    [("state", OneHotEncoder(drop="first", handle_unknown="ignore"), ["State"])],
    remainder="passthrough",
)
model = make_pipeline(preprocessor, LinearRegression())
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

# Predict profit for a new company
new_company = pd.DataFrame(
    {
        "R&D Spend": [140000],
        "Administration": [100000],
        "Marketing Spend": [150000],
        "State": ["Florida"],
    }
)
print("Predicted Profit:", round(model.predict(new_company)[0], 2))
