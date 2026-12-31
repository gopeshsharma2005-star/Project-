"""
Logistic Regression — Beginner-Friendly Classification Implementation
=====================================================================
Predicts whether a breast tumor is Malignant (0) or Benign (1) using
Scikit-learn's built-in Breast Cancer Wisconsin dataset.

Demonstrates full Phase 5 classification evaluation:
Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC,
Precision-Recall Curve, Log Loss, and class balance awareness.

Run directly in Spyder (F5) or via terminal:
    python logistic_regression.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 2. Load the built-in Breast Cancer dataset
cancer = load_breast_cancer(as_frame=True)
df = cancer.frame.copy()

# 3. Understand the dataset
print("=== DATASET OVERVIEW ===")
print("Shape (rows, columns):", df.shape)
print("Target classes: 0 = Malignant, 1 = Benign")
print("\nClass distribution (check for imbalance):")
class_counts = df["target"].value_counts()
for cls, count in class_counts.items():
    label = cancer.target_names[cls]
    print(f"  Class {cls} ({label}): {count} ({count / len(df) * 100:.1f}%)")

# 4. Data quality check
print("\nMissing values:", int(df.isnull().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

# 5. Separate features (X) and target (y)
X = df.drop(columns=["target"])
y = df["target"]

# 6. Stratified train/test split (preserves exact class ratio in train and test!)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTraining samples: {len(X_train)} | Testing samples: {len(X_test)}")

# 7. Build a leak-free Pipeline
# Scaling ensures gradient optimization converges fast and L2 penalty treats all 30 features fairly.
model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ]
)

# 8. Train the model
model.fit(X_train, y_train)

# 9. Predict class labels AND predicted probabilities
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of class 1 (Benign)

# 10. Full Classification Evaluation
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
pr_auc = average_precision_score(y_test, y_prob)
ll = log_loss(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)

print("\n=== MODEL EVALUATION (TEST SET) ===")
print(f"Accuracy    : {acc:.4f}")
print(f"Precision   : {prec:.4f}")
print(f"Recall      : {rec:.4f}")
print(f"F1-Score    : {f1:.4f}")
print(f"ROC-AUC     : {roc_auc:.4f}")
print(f"PR-AUC      : {pr_auc:.4f}")
print(f"Log Loss    : {ll:.4f} (lower is better)")
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=cancer.target_names))

# 11. Interpret top influential features (positive -> more likely Benign; negative -> Malignant)
coef_df = pd.DataFrame(
    {
        "Feature": X.columns,
        "Coefficient": model.named_steps["classifier"].coef_[0],
    }
).sort_values(by="Coefficient", key=abs, ascending=False)
print("=== TOP 8 MOST INFLUENTIAL FEATURES ===")
print(coef_df.head(8).to_string(index=False))

# 12. Visualize Confusion Matrix, ROC Curve, and Precision-Recall Curve
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=cancer.target_names, cmap="Blues", ax=axes[0]
)
axes[0].set_title("Confusion Matrix")

fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, color="crimson", linewidth=2, label=f"ROC (AUC = {roc_auc:.4f})")
axes[1].plot([0, 1], [0, 1], "k--", label="Random Guess")
axes[1].set_title("ROC Curve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate (Recall)")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
axes[2].plot(recall_vals, precision_vals, color="teal", linewidth=2, label=f"PR (AP = {pr_auc:.4f})")
axes[2].set_title("Precision-Recall Curve")
axes[2].set_xlabel("Recall")
axes[2].set_ylabel("Precision")
axes[2].legend()
axes[2].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
