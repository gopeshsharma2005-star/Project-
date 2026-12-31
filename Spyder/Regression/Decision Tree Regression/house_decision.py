import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

# Sample house dataset
df = pd.DataFrame(
    {
        "House_Size": [5500, 5680, 6920, 6980, 9520, 8080],
        "House_Price": [200000, 250000, 300000, 450000, 50000, 60000],
        "House_Location": ["North", "South", "South", "West", "East", "West"],
        "House_Nearest Metro": ["No", "No", "No", "Yes", "Yes", "Yes"],
    }
)

X = df.drop("House_Price", axis=1)
y = df["House_Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# Encode categorical columns and train Decision Tree Regressor
preprocessor = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), ["House_Location", "House_Nearest Metro"])],
    remainder="passthrough",
)
model = make_pipeline(preprocessor, DecisionTreeRegressor(max_depth=3, random_state=42))
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print("Actual:", y_test.tolist())
print("Predicted:", y_pred.tolist())
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
