"""
Random Forest Classification — Beginner-Friendly Implementation
===============================================================
Combines 200 diverse Decision Trees (Bagging + random feature splits) to
classify tumors with high accuracy, low variance, and built-in OOB validation.

Run directly in Spyder (F5) or via terminal:
    python random_forest_classification.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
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

# 5. Train Random Forest Classifier with Out-of-Bag score enabled
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=2,
    oob_score=True,
    random_state=42,
    n_jobs=-1,
)
rf_model.fit(X_train, y_train)

# 6. Predict labels and probabilities
y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:, 1]

# 7. Evaluate model
print("\n=== MODEL EVALUATION (RANDOM FOREST CLASSIFIER) ===")
print(f"Train Accuracy          : {accuracy_score(y_train, rf_model.predict(X_train)):.4f}")
print(f"Out-of-Bag (OOB) Acc    : {rf_model.oob_score_:.4f}")
print(f"Test  Accuracy          : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision               : {precision_score(y_test, y_pred):.4f}")
print(f"Recall                  : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score                : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC                 : {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC                  : {average_precision_score(y_test, y_prob):.4f}")
print(f"Log Loss                : {log_loss(y_test, y_prob):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=cancer.target_names))

# 8. Top 10 most important features
imp_df = pd.DataFrame(
    {"Feature": X.columns, "Importance": rf_model.feature_importances_.round(4)}
).sort_values(by="Importance", ascending=False)
print("=== TOP 10 FEATURE IMPORTANCES ===")
print(imp_df.head(10).to_string(index=False))

# 9. Visualize Confusion Matrix, ROC/PR Curves, and Top Feature Importances
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=cancer.target_names, cmap="Blues", ax=axes[0]
)
axes[0].set_title("Confusion Matrix")

fpr, tpr, _ = roc_curve(y_test, y_prob)
prec_vals, rec_vals, _ = precision_recall_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, color="crimson", linewidth=2, label=f"ROC (AUC={roc_auc_score(y_test, y_prob):.4f})")
axes[1].plot(rec_vals, prec_vals, color="teal", linewidth=2, label=f"PR (AP={average_precision_score(y_test, y_prob):.4f})")
axes[1].set_title("ROC & Precision-Recall Curves")
axes[1].set_xlabel("FPR / Recall")
axes[1].set_ylabel("TPR / Precision")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

top10 = imp_df.head(10).sort_values(by="Importance")
axes[2].barh(top10["Feature"], top10["Importance"], color="seagreen")
axes[2].set_title("Top 10 Feature Importances")
axes[2].set_xlabel("Relative Importance")
axes[2].grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
