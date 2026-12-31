import numpy as np
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.tree import DecisionTreeClassifier

# Study Hours -> Result (0 = Fail, 1 = Pass)
X = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array([0, 0, 0, 1, 1, 1])

# Leave-One-Out Cross-Validation (LOOCV)
model = DecisionTreeClassifier(random_state=0)
scores = cross_val_score(model, X, y, cv=LeaveOneOut(), scoring="accuracy")

print("Fold Accuracies:", scores)
print("Average LOOCV Accuracy:", round(scores.mean() * 100, 2), "%")
