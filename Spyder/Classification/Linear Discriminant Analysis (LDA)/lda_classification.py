import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Binary Classification with LDA (Breast Cancer)
cancer = load_breast_cancer(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    cancer.data, cancer.target, test_size=0.20, random_state=42, stratify=cancer.target
)

model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("LDA Accuracy (Breast Cancer):", round(accuracy_score(y_test, y_pred), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 2. 2D LDA Projection on 3-Class Wine dataset
wine = load_wine(as_frame=True)
Xw_train, Xw_test, yw_train, yw_test = train_test_split(
    wine.data, wine.target, test_size=0.20, random_state=42, stratify=wine.target
)
wine_lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=2))
wine_lda.fit(Xw_train, yw_train)
Xw_2d = wine_lda.transform(Xw_test)
print("LDA Accuracy (Wine):", round(accuracy_score(yw_test, wine_lda.predict(Xw_test)), 4))

for cls_idx, cls_name in enumerate(wine.target_names):
    plt.scatter(Xw_2d[yw_test == cls_idx, 0], Xw_2d[yw_test == cls_idx, 1], label=cls_name)
plt.title("LDA 2D Projection (Wine Test Set)")
plt.xlabel("LD1")
plt.ylabel("LD2")
plt.legend()
plt.show()
