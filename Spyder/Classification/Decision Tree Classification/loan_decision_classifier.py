"""
Decision Tree Classification — Loan Approval Practice Script (Relocated Original)
=================================================================================
Preserves your original 'Loan Decision' script (originally placed inside
Regression/Decision Tree Regression/ even though it used DecisionTreeClassifier),
now placed properly under Classification with train/test evaluation and comments.
"""

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Original small loan approval practice dataset
data = {
    "Credit_Score": [550, 580, 620, 680, 720, 780],
    "Income": [20, 25, 30, 45, 50, 60],
    "Age": [22, 25, 28, 35, 40, 45],
    "Loan": ["No", "No", "No", "Yes", "Yes", "Yes"],
}
df = pd.DataFrame(data)
print("Loan Practice Dataset:")
print(df)

# 2. Separate features (X) and target (y)
X = df[["Credit_Score", "Income", "Age"]]
y = df["Loan"]

# 3. Stratified split (2 test rows: 1 No, 1 Yes)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42, stratify=y
)

# 4. Train Decision Tree Classifier
model = DecisionTreeClassifier(max_depth=2, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate on test set
y_pred = model.predict(X_test)
print("\nActual    :", y_test.tolist())
print("Predicted :", y_pred.tolist())
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.2f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred, labels=["No", "Yes"]))

# 6. Feature importances
print("\nFeature Importances:")
for feature, score in zip(X.columns, model.feature_importances_):
    print(f"  {feature}: {score:.2f}")

# 7. Predict for a new applicant
new_applicant = pd.DataFrame({"Credit_Score": [700], "Income": [48], "Age": [36]})
print("\nNew Applicant Prediction (Credit=700, Income=48, Age=36):", model.predict(new_applicant)[0])
