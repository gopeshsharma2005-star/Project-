import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Load dataset
cancer = load_breast_cancer(as_frame=True)
X = cancer.data
y = cancer.target

# Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Create and train pruned Decision Tree Classifier
model = DecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_leaf=5, random_state=42)
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Print results
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n", classification_report(y_test, y_pred, target_names=cancer.target_names))

# Plot the decision tree
plt.figure(figsize=(12, 6))
plot_tree(
    model,
    feature_names=list(X.columns),
    class_names=list(cancer.target_names),
    filled=True,
    rounded=True,
    fontsize=8,
)
plt.title("Decision Tree Classification (max_depth=3)")
plt.show()
