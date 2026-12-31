import sys

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

# Optional dependency check
try:
    from xgboost import XGBClassifier
except ImportError:
    print("xgboost is not installed. Install it using: pip install xgboost")
    sys.exit(0)

# Load dataset
cancer = load_breast_cancer(as_frame=True)
X = cancer.data
y = cancer.target

# Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Create and train XGBoost Classifier
model = XGBClassifier(
    n_estimators=120,
    learning_rate=0.05,
    max_depth=3,
    eval_metric="logloss",
    random_state=42,
)
model.fit(X_train, y_train)

# Predict and print results
y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("F1-Score:", round(f1_score(y_test, y_pred), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
