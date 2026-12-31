import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Student Pass/Fail dataset
df = pd.DataFrame(
    {
        "StudyHours": [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 2,
            3, 4, 5, 6, 7, 8, 9, 1, 5, 7,
            2, 4, 6, 8, 3, 9, 5, 6, 1, 8,
        ],
        "Attendance": [
            30, 40, 50, 60, 70, 80, 90, 95, 98, 35,
            45, 65, 75, 85, 92, 96, 99, 25, 55, 88,
            42, 62, 82, 94, 48, 97, 72, 78, 20, 93,
        ],
        "Pass": [
            0, 0, 0, 0, 1, 1, 1, 1, 1, 0,
            0, 1, 1, 1, 1, 1, 1, 0, 0, 1,
            0, 0, 1, 1, 0, 1, 1, 1, 0, 1,
        ],
    }
)

X = df[["StudyHours", "Attendance"]]
y = df["Pass"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# Base models
tree = DecisionTreeClassifier(max_depth=2, random_state=42)
logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))

# Bagging, AdaBoost, and Stacking ensembles
models = {
    "Bagging": BaggingClassifier(estimator=tree, n_estimators=10, random_state=42),
    "AdaBoost": AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=10, random_state=42),
    "Stacking": StackingClassifier(
        estimators=[("tree", tree), ("logistic", logistic), ("knn", knn)],
        final_estimator=LogisticRegression(),
        cv=3,
    ),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\n{name} Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Predict for a new student using Stacking
new_student = pd.DataFrame({"StudyHours": [6], "Attendance": [85]})
pred = models["Stacking"].predict(new_student)[0]
print("\nNew Student Prediction:", "PASS" if pred == 1 else "FAIL")
