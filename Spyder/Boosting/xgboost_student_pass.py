import sys

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

# Optional dependency check
try:
    from xgboost import XGBClassifier
except ImportError:
    print("xgboost is not installed. Install it using: pip install xgboost")
    sys.exit(0)

# Student Pass/Fail dataset
df = pd.DataFrame(
    {
        "StudyHours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 4, 6, 7, 3, 5, 8, 9, 1, 3, 6, 9],
        "Attendance": [40, 45, 50, 55, 60, 65, 70, 85, 42, 58, 68, 75, 48, 62, 88, 95, 35, 52, 72, 98],
        "Result": [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1],
    }
)

X = df[["StudyHours", "Attendance"]]
y = df["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, eval_metric="logloss", random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

new_student = pd.DataFrame({"StudyHours": [6], "Attendance": [75]})
print("New Student Prediction:", "Pass" if model.predict(new_student)[0] == 1 else "Fail")
