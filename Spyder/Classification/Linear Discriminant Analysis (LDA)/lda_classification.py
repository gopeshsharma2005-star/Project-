"""
Linear Discriminant Analysis (LDA) — Beginner-Friendly Implementation
=====================================================================
A generative classifier that models each class as a Gaussian distribution
sharing the SAME covariance matrix, producing a straight linear boundary —
and also projects data onto maximally separating axes!

Run directly in Spyder (F5) or via terminal:
    python lda_classification.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 2. Load Breast Cancer dataset (Binary Classification)
cancer = load_breast_cancer(as_frame=True)
X = cancer.data
y = cancer.target

print("=== DATASET OVERVIEW (BREAST CANCER) ===")
print("Shape:", X.shape)
print("Missing values:", int(X.isnull().sum().sum()))

# 3. Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Build leak-free Pipeline with LDA
lda_model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis()),
    ]
)
lda_model.fit(X_train, y_train)

# 5. Predict labels and probabilities
y_pred = lda_model.predict(X_test)
y_prob = lda_model.predict_proba(X_test)[:, 1]

# 6. Evaluate binary classification performance
print("\n=== MODEL EVALUATION (LDA — BREAST CANCER) ===")
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score  : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC    : {average_precision_score(y_test, y_prob):.4f}")
print(f"Log Loss  : {log_loss(y_test, y_prob):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=cancer.target_names))

# 7. Bonus: LDA as Supervised Dimensionality Reduction on 3-Class Wine Dataset
wine = load_wine(as_frame=True)
Xw_train, Xw_test, yw_train, yw_test = train_test_split(
    wine.data, wine.target, test_size=0.20, random_state=42, stratify=wine.target
)
wine_lda = Pipeline([("scaler", StandardScaler()), ("lda", LinearDiscriminantAnalysis(n_components=2))])
wine_lda.fit(Xw_train, yw_train)
Xw_test_2d = wine_lda.transform(Xw_test)
print("=== BONUS: MULTICLASS WINE DATASET (3 classes -> 2 LDA axes) ===")
print(f"Wine Test Accuracy: {accuracy_score(yw_test, wine_lda.predict(Xw_test)):.4f}")

# 8. Visualize Breast Cancer Confusion Matrix & Wine 2D LDA Projection
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=cancer.target_names, cmap="Blues", ax=axes[0]
)
axes[0].set_title("LDA Confusion Matrix (Breast Cancer)")

for cls_idx, cls_name in enumerate(wine.target_names):
    mask = yw_test == cls_idx
    axes[1].scatter(Xw_test_2d[mask, 0], Xw_test_2d[mask, 1], label=cls_name, s=60, alpha=0.85)
axes[1].set_title("LDA 2D Supervised Projection (Wine Test Set)")
axes[1].set_xlabel("LD1 (Linear Discriminant 1)")
axes[1].set_ylabel("LD2 (Linear Discriminant 2)")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
