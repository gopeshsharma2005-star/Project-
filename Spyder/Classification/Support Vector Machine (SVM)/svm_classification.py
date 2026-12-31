"""
Support Vector Machine (SVM) Classification — Beginner-Friendly Implementation
==============================================================================
Finds the maximum-margin separating boundary between classes, comparing Linear
and RBF kernels on Scikit-learn's Breast Cancer dataset.

Run directly in Spyder (F5) or via terminal:
    python svm_classification.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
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
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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

# 5. Compare SVM Kernels (Linear, RBF, Polynomial) with StandardScaler
# CalibratedClassifierCV wraps SVC cleanly (recommended in scikit-learn 1.9+) so we can
# obtain calibrated probabilities for ROC-AUC and Log Loss without deprecation warnings.
configs = [
    ("linear", 0.1),
    ("linear", 1.0),
    ("rbf", 1.0),
    ("rbf", 10.0),
    ("poly", 1.0),
]
rows = []
models = {}

for kernel, c_val in configs:
    base_svc = SVC(kernel=kernel, C=c_val, random_state=42)
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("svc", CalibratedClassifierCV(base_svc, ensemble=False)),
        ]
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    key = f"{kernel} (C={c_val})"
    models[key] = pipe
    fitted_svc = pipe.named_steps["svc"].calibrated_classifiers_[0].estimator
    rows.append(
        {
            "Config": key,
            "Support_Vectors": int(sum(fitted_svc.n_support_)),
            "Accuracy": round(accuracy_score(y_test, pred), 4),
            "F1": round(f1_score(y_test, pred), 4),
            "ROC_AUC": round(roc_auc_score(y_test, prob), 4),
            "Log_Loss": round(log_loss(y_test, prob), 4),
        }
    )

comp_df = pd.DataFrame(rows)
print("\n=== SVM KERNEL COMPARISON ===")
print(comp_df.to_string(index=False))

# 6. Evaluate best SVM model
best_key = comp_df.loc[comp_df["F1"].idxmax(), "Config"]
best_model = models[best_key]
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print(f"\n=== FINAL SVM MODEL ({best_key}) ===")
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score  : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC    : {average_precision_score(y_test, y_prob):.4f}")
print(f"Log Loss  : {log_loss(y_test, y_prob):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=cancer.target_names))

# 7. Visualize Confusion Matrix and ROC Curve
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=cancer.target_names, cmap="Greens", ax=axes[0]
)
axes[0].set_title(f"SVM Confusion Matrix ({best_key})")

fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, color="darkgreen", linewidth=2, label=f"ROC (AUC = {roc_auc_score(y_test, y_prob):.4f})")
axes[1].plot([0, 1], [0, 1], "k--", label="Random Guess")
axes[1].set_title("SVM ROC Curve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
