"""
Quadratic Discriminant Analysis (QDA) — Beginner-Friendly Implementation
========================================================================
Like LDA, QDA models each class with a Gaussian distribution — BUT allows
each class to have its OWN covariance matrix, creating flexible curved
(quadratic) decision boundaries.

Run directly in Spyder (F5) or via terminal:
    python qda_classification.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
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

# 2. Load Breast Cancer dataset
cancer = load_breast_cancer(as_frame=True)
X = cancer.data
y = cancer.target

print("=== DATASET OVERVIEW ===")
print("Shape:", X.shape)
print("Missing values:", int(X.isnull().sum().sum()))

# 3. Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Tune QDA's reg_param (covariance regularization)
# Because QDA estimates a full 30x30 covariance matrix PER CLASS, collinear features
# in Breast Cancer make reg_param=0.0 singular (LinAlgError in scikit-learn 1.9+).
# Adding a small reg_param stabilizes the covariance matrix cleanly!
reg_values = [0.01, 0.05, 0.1, 0.3, 0.5]
rows = []
models = {}

for reg in reg_values:
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("qda", QuadraticDiscriminantAnalysis(reg_param=reg)),
        ]
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    models[reg] = pipe
    rows.append(
        {
            "reg_param": reg,
            "Accuracy": round(accuracy_score(y_test, pred), 4),
            "F1": round(f1_score(y_test, pred), 4),
            "ROC_AUC": round(roc_auc_score(y_test, prob), 4),
            "Log_Loss": round(log_loss(y_test, prob), 4),
        }
    )

reg_df = pd.DataFrame(rows)
print("\n=== QDA REGULARIZATION COMPARISON ===")
print(reg_df.to_string(index=False))

# 5. Select best QDA model and compare with LDA
best_reg = float(reg_df.loc[reg_df["F1"].idxmax(), "reg_param"])
qda_model = models[best_reg]
y_pred = qda_model.predict(X_test)
y_prob = qda_model.predict_proba(X_test)[:, 1]

lda_ref = Pipeline([("scaler", StandardScaler()), ("lda", LinearDiscriminantAnalysis())])
lda_ref.fit(X_train, y_train)
lda_acc = accuracy_score(y_test, lda_ref.predict(X_test))

print(f"\n=== FINAL QDA MODEL (reg_param={best_reg}) ===")
print(f"LDA Reference Accuracy : {lda_acc:.4f}")
print(f"QDA Accuracy           : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision              : {precision_score(y_test, y_pred):.4f}")
print(f"Recall                 : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score               : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC                : {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC                 : {average_precision_score(y_test, y_prob):.4f}")
print(f"Log Loss               : {log_loss(y_test, y_prob):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=cancer.target_names))

# 6. Visualize Confusion Matrix and ROC Curve
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=cancer.target_names, cmap="PuRd", ax=axes[0]
)
axes[0].set_title(f"QDA Confusion Matrix (reg_param={best_reg})")

fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, color="mediumvioletred", linewidth=2, label=f"QDA ROC (AUC={roc_auc_score(y_test, y_prob):.4f})")
axes[1].plot([0, 1], [0, 1], "k--", label="Random Guess")
axes[1].set_title("QDA ROC Curve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
