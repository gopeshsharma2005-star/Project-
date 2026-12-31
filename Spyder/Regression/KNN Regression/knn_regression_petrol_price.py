from pathlib import Path
import sys

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Load dataset from datasets folder
DATA_PATH = Path(__file__).resolve().parents[3] / "datasets" / "Petrol_Price_1_Year_Dataset.csv"
if not DATA_PATH.exists():
    print("Dataset not found:", DATA_PATH)
    sys.exit(0)

dataset = pd.read_csv(DATA_PATH)
dataset.columns = dataset.columns.str.strip()
X = dataset.iloc[:, 1:2].apply(pd.to_numeric, errors="coerce")
y = pd.to_numeric(dataset.iloc[:, 2], errors="coerce")

valid = y.notna()
X, y = X.loc[valid], y.loc[valid]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

model = make_pipeline(
    SimpleImputer(strategy="mean"),
    StandardScaler(),
    KNeighborsRegressor(n_neighbors=3, weights="distance"),
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

new_oil = pd.DataFrame({X.columns[0]: [70]})
print("Predicted Petrol Price (Crude Oil=70):", round(model.predict(new_oil)[0], 2))
