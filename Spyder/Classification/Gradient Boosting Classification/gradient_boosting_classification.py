"""
Gradient Boosting Classification — Beginner-Friendly Implementation
===================================================================
Builds shallow trees sequentially to minimize classification Log Loss
(binary cross-entropy), learning from residual probability errors.

Run directly in Spyder (F5) or via terminal:
    python gradient_boosting_classification.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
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

# 2. Load dataset
cancer = load_breast_cancer(as_frame=True)
df = cancer.frame.copy()

print("=== DATASET OVERVIEW ===")
print("Shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))

# 3. Separate features and target
X = df.drop(columns=["target"])
y = df["target"]

# 4. Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 5. Train Gradient Boosting Classifier
gbc_model = GradientBoostingClassifier(
    n_estimators=120,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    random_state=42,
)
gbc_model.fit(X_train, y_train)

# 6. Predict labels and probabilities
y_pred = gbc_model.predict(X_test)
y_prob = gbc_model.predict_proba(X_test)[:, 1]

# 7. Evaluate model
print("\n=== MODEL EVALUATION (GRADIENT BOOSTING CLASSIFIER) ===")
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score  : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC    : {average_precision_score(y_test, y_prob):.4f}")
print(f"Log Loss  : {log_loss(y_test, y_prob):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=cancer.target_names))

# 8. Track staged Log Loss across trees
train_ll = [log_loss(y_train, p[:, 1]) for p in gbc_model.staged_predict_proba(X_train)]
test_ll = [log_loss(y_test, p[:, 1]) for p in gbc_model.staged_predict_proba(X_test)]
best_iter = int(np.argmin(test_ll)) + 1
print(f"Lowest Test Log Loss occurred at tree #{best_iter}: {min(test_ll):.4f}")

# 9. Visualize Staged Log Loss and Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

stages = np.arange(1, len(train_ll) + 1)
axes[0].plot(stages, train_ll, label="Train Log Loss", color="steelblue", linewidth=2)
axes[0].plot(stages, test_ll, label="Test Log Loss", color="crimson", linewidth=2)
axes[0].axvline(best_iter, color="gray", linestyle="--", label=f"Best Tree ({best_iter})")
axes[0].set_title("Boosting Progress: Log Loss vs Number of Trees")
axes[0].set_xlabel("Number of Trees")
axes[0].set_ylabel("Log Loss (Lower is Better)")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=cancer.target_names, cmap="Blues", ax=axes[1]
)
axes[1].set_title("Confusion Matrix")

plt.tight_layout()
plt.show()
