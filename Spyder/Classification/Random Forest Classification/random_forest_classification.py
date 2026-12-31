import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Load dataset
cancer = load_breast_cancer(as_frame=True)
X = cancer.data
y = cancer.target

# Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Create and train Random Forest Classifier
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=2,
    oob_score=True,
    random_state=42,
)
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Print results
print("OOB Accuracy:", round(model.oob_score_, 4))
print("Test Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n", classification_report(y_test, y_pred, target_names=cancer.target_names))

# Plot top 8 important features
imp = pd.Series(model.feature_importances_, index=X.columns).nlargest(8).sort_values()
imp.plot(kind="barh", color="seagreen")
plt.title("Random Forest — Top 8 Feature Importances")
plt.xlabel("Importance")
plt.show()
