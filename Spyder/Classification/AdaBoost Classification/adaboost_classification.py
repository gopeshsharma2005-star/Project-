"""
AdaBoost Classification — Beginner-Friendly Implementation
==========================================================
Trains sequential decision stumps (depth-1 trees), increasing sample weights
on misclassified cases so later stumps focus harder on tricky examples.

Run directly in Spyder (F5) or via terminal:
    python adaboost_classification.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier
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
from sklearn.tree import DecisionTreeClassifier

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

# 5. Baseline: single Decision Stump (max_depth=1)
stump = DecisionTreeClassifier(max_depth=1, random_state=42)
stump.fit(X_train, y_train)
stump_acc = accuracy_score(y_test, stump.predict(X_test))

# 6. Train AdaBoost Classifier combining 100 Decision Stumps
ada_model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1, random_state=42),
    n_estimators=100,
    learning_rate=0.5,
    random_state=42,
)
ada_model.fit(X_train, y_train)

y_pred = ada_model.predict(X_test)
y_prob = ada_model.predict_proba(X_test)[:, 1]

# 7. Evaluate model
print("\n=== MODEL EVALUATION (ADABOOST CLASSIFIER) ===")
print(f"Single Stump (depth=1) Accuracy : {stump_acc:.4f}")
print(f"AdaBoost Test Accuracy          : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision                       : {precision_score(y_test, y_pred):.4f}")
print(f"Recall                          : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score                        : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC                         : {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC                          : {average_precision_score(y_test, y_prob):.4f}")
print(f"Log Loss                        : {log_loss(y_test, y_prob):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=cancer.target_names))

# 8. Top feature importances
imp_df = pd.DataFrame(
    {"Feature": X.columns, "Importance": ada_model.feature_importances_.round(4)}
).sort_values(by="Importance", ascending=False)
print("=== TOP 8 FEATURE IMPORTANCES ===")
print(imp_df.head(8).to_string(index=False))

# 9. Visualize Confusion Matrix and Top Feature Importances
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=cancer.target_names, cmap="YlOrBr", ax=axes[0]
)
axes[0].set_title("AdaBoost Confusion Matrix")

top8 = imp_df.head(8).sort_values(by="Importance")
axes[1].barh(top8["Feature"], top8["Importance"], color="darkgoldenrod")
axes[1].set_title("Top 8 AdaBoost Feature Importances")
axes[1].set_xlabel("Relative Importance")
axes[1].grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
