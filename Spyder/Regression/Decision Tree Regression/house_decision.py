"""
Decision Tree Regression — House Feature Importance Demo (Preserved Original)
=============================================================================
Preserves the original small House Decision script (categorical encoding +
DecisionTreeRegressor feature importance), upgraded with a ColumnTransformer
Pipeline, train/test evaluation, and clear educational notes.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

# 1. Original small practice dataset
data = {
    "House_Size": [5500, 5680, 6920, 6980, 9520, 8080],
    "House_Price": [200000, 250000, 300000, 450000, 50000, 60000],
    "House_Location": ["North", "South", "South", "West", "East", "West"],
    "House_Nearest Metro": ["No", "No", "No", "Yes", "Yes", "Yes"],
}
df = pd.DataFrame(data)
print("Original Practice Dataset:")
print(df)

# 2. Separate features and target
X = df.drop("House_Price", axis=1)
y = df["House_Price"]

# 3. Split data (note: 6 rows is very small; see decision_tree_regression.py for a full 442-row dataset)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# 4. Leak-free preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            ["House_Location", "House_Nearest Metro"],
        )
    ],
    remainder="passthrough",
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", DecisionTreeRegressor(max_depth=3, random_state=42)),
    ]
)
model.fit(X_train, y_train)

# 5. Predict and evaluate
y_pred = model.predict(X_test)
print("\nActual Prices    :", y_test.tolist())
print("Predicted Prices :", np.round(y_pred, 2).tolist())
print(f"MAE              : {mean_absolute_error(y_test, y_pred):.2f}")
print(f"RMSE             : {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")

# 6. Display feature importances
feature_names = model.named_steps["preprocessor"].get_feature_names_out()
importances = model.named_steps["regressor"].feature_importances_
print("\nFeature Importances:")
for name, score in zip(feature_names, importances):
    print(f"  {name}: {score:.2f}")
