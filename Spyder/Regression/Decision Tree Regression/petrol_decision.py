"""
Decision Tree Regression — Petrol Price Practice Script (Preserved Original)
============================================================================
Preserves the original Petrol Decision script, upgraded with relative pathlib
path, leak-free Pipeline, train/test split, metrics, and missing-CSV notice.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

# 1. Resolve dataset path
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = REPO_ROOT / "datasets" / "Petrol_Price_1_Year_Dataset.csv"

if not DATA_PATH.exists():
    print(f"Dataset not found: {DATA_PATH}")
    print("This preserved script requires your original 'Petrol_Price_1_Year_Dataset.csv'.")
    print("Place the CSV inside 'datasets/' and run again.")
    print("For a standalone runnable demo, run 'decision_tree_regression.py' in this folder.")
    sys.exit(0)

# 2. Load dataset
dataset = pd.read_csv(DATA_PATH)
y = pd.to_numeric(dataset.iloc[:, -1], errors="coerce")
X = dataset.iloc[:, :-1].loc[y.notna()].copy()
y = y.loc[y.notna()]

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 4. Build leak-free Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="mean"), num_cols),
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            cat_cols,
        ),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", DecisionTreeRegressor(max_depth=4, random_state=42)),
    ]
)
model.fit(X_train, y_train)

# 5. Evaluate
y_pred = model.predict(X_test)
print(f"MAE      : {mean_absolute_error(y_test, y_pred):.4f}")
print(f"RMSE     : {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
print(f"R2 Score : {r2_score(y_test, y_pred):.4f}")
