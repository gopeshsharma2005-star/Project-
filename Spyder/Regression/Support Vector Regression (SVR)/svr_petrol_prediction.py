from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# Load dataset from datasets folder
DATA_PATH = Path(__file__).resolve().parents[3] / "datasets" / "Petrol_Price_1_Year_Dataset.csv"
if not DATA_PATH.exists():
    print("Dataset not found:", DATA_PATH)
    sys.exit(0)

dataset = pd.read_csv(DATA_PATH).dropna()
X = dataset.iloc[:, 1:2]
y = dataset.iloc[:, 2]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, epsilon=0.1))
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

new_oil = pd.DataFrame({X.columns[0]: [85]})
print("Predicted Petrol Price (Crude Oil=85):", round(model.predict(new_oil)[0], 2))

x_grid = pd.DataFrame({X.columns[0]: np.linspace(X.iloc[:, 0].min(), X.iloc[:, 0].max(), 150)})
plt.scatter(X, y, color="red", label="Actual")
plt.plot(x_grid.iloc[:, 0], model.predict(x_grid), color="blue", label="SVR Fit")
plt.title("SVR Petrol Price Prediction")
plt.xlabel("Crude Oil Price")
plt.ylabel("Petrol Price")
plt.legend()
plt.show()
