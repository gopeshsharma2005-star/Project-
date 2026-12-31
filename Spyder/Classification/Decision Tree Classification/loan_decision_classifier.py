import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Sample loan approval dataset
df = pd.DataFrame(
    {
        "Credit_Score": [550, 580, 620, 680, 720, 780],
        "Income": [20, 25, 30, 45, 50, 60],
        "Age": [22, 25, 28, 35, 40, 45],
        "Loan": ["No", "No", "No", "Yes", "Yes", "Yes"],
    }
)

X = df[["Credit_Score", "Income", "Age"]]
y = df["Loan"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42, stratify=y
)

# Train Decision Tree Classifier
model = DecisionTreeClassifier(max_depth=2, random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print("Actual:", y_test.tolist())
print("Predicted:", y_pred.tolist())
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred, labels=["No", "Yes"]))

# Predict for a new applicant
new_applicant = pd.DataFrame({"Credit_Score": [700], "Income": [48], "Age": [36]})
print("New Applicant Loan Prediction:", model.predict(new_applicant)[0])
