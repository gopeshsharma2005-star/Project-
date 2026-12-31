import sys

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Optional dependency check
try:
    from xgboost import XGBRegressor
except ImportError:
    print("xgboost is not installed. Install it using: pip install xgboost")
    sys.exit(0)

# Load dataset
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame

# Select features and target
X = df.drop(columns=["target"])
y = df["target"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Create and train XGBoost Regressor
model = XGBRegressor(
    n_estimators=120,
    learning_rate=0.05,
    max_depth=3,
    random_state=42,
)
model.fit(X_train, y_train)

# Predict and print results
y_pred = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))
