from pathlib import Path
import sys

import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Load dataset from datasets folder
DATA_PATH = Path(__file__).resolve().parents[4] / "datasets" / "SE.csv"
if not DATA_PATH.exists():
    print("Dataset not found:", DATA_PATH)
    sys.exit(0)

dataset = pd.read_csv(DATA_PATH)
X = dataset.iloc[:, 0:1]
y = dataset.iloc[:, 1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

model = make_pipeline(
    StandardScaler(),
    SGDRegressor(max_iter=2000, tol=1e-4, learning_rate="constant", eta0=0.01, random_state=42),
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

new_exp = pd.DataFrame({X.columns[0]: [1.8]})
print("Predicted Salary (1.8 yrs):", round(model.predict(new_exp)[0], 2))
