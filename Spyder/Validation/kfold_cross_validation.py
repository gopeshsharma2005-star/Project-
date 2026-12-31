import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

# Study Hours -> Result (0 = Fail, 1 = Pass)
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# 5-Fold Cross-Validation
model = DecisionTreeClassifier(random_state=0)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=kf, scoring="accuracy")

print("Fold Accuracies:", scores)
print("Average 5-Fold Accuracy:", round(scores.mean() * 100, 2), "%")
