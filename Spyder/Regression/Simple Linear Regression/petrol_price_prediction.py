from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

# Load dataset from datasets folder
DATA_PATH = Path(__file__).resolve().parents[3] / "datasets" / "Petrol_Price_1_Year_Dataset.csv"
if not DATA_PATH.exists():
    print("Dataset not found:", DATA_PATH)
    sys.exit(0)

dataset = pd.read_csv(DATA_PATH)
X = dataset.iloc[:, 1:2]
y = dataset.iloc[:, -1]

valid = y.notna()
X, y = X.loc[valid], y.loc[valid]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=0)

# Impute missing values and fit Linear Regression
model = make_pipeline(SimpleImputer(strategy="mean"), LinearRegression())
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

new_price = pd.DataFrame({X.columns[0]: [100]})
print("Predicted Petrol Price (Crude Oil=100):", round(model.predict(new_price)[0], 2))

order = np.argsort(X_train.iloc[:, 0].values)
plt.scatter(X_train, y_train, color="red", label="Train")
plt.plot(X_train.iloc[order, 0], model.predict(X_train.iloc[order]), color="blue", label="Fit")
plt.title("Petrol Price Prediction")
plt.xlabel("Crude Oil Price (USD)")
plt.ylabel("Petrol Price (Rupees)")
plt.legend()
plt.show()
