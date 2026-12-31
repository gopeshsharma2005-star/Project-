"""
Decision Tree Classification — Beginner-Friendly Implementation
===============================================================
Learns clear yes/no rules using Gini Impurity (or Entropy) to classify
breast tumors, demonstrating how max_depth prevents tree overfitting.

Run directly in Spyder (F5) or via terminal:
    python decision_tree_classification.py
"""

# 1. Import required libraries
import matplotlib.pyplot as plt
import pandas as pd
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
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 2. Load dataset
cancer = load_breast_cancer(as_frame=True)
df = cancer.frame.copy()

print("=== DATASET OVERVIEW ===")
print("Shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))

# 3. Separate features and target (Decision Trees do not need feature scaling)
X = df.drop(columns=["target"])
y = df["target"]

# 4. Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 5. Compare max_depth values to see overfitting on deep trees
depth_rows = []
for depth in [2, 3, 4, 6, None]:
    clf = DecisionTreeClassifier(criterion="gini", max_depth=depth, random_state=42)
    clf.fit(X_train, y_train)
    depth_rows.append(
        {
            "max_depth": str(depth),
            "Train_Acc": round(accuracy_score(y_train, clf.predict(X_train)), 4),
            "Test_Acc": round(accuracy_score(y_test, clf.predict(X_test)), 4),
            "Test_F1": round(f1_score(y_test, clf.predict(X_test)), 4),
        }
    )

depth_df = pd.DataFrame(depth_rows)
print("\n=== TREE DEPTH VS OVERFITTING ===")
print(depth_df.to_string(index=False))

# 6. Train clean pruned Decision Tree (max_depth=3)
tree_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_leaf=5,
    random_state=42,
)
tree_model.fit(X_train, y_train)

y_pred = tree_model.predict(X_test)
y_prob = tree_model.predict_proba(X_test)[:, 1]

# 7. Evaluate model
print("\n=== FINAL DECISION TREE CLASSIFIER (max_depth=3, min_samples_leaf=5) ===")
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score  : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC    : {average_precision_score(y_test, y_prob):.4f}")
print(f"Log Loss  : {log_loss(y_test, y_prob):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=cancer.target_names))

# 8. Feature importances
imp_df = pd.DataFrame(
    {"Feature": X.columns, "Importance": tree_model.feature_importances_.round(4)}
)
imp_df = imp_df[imp_df["Importance"] > 0].sort_values(by="Importance", ascending=False)
print("=== ACTIVE FEATURES USED BY THE TREE ===")
print(imp_df.to_string(index=False))

# 9. Visualize Decision Tree and Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [2.2, 1]})

plot_tree(
    tree_model,
    feature_names=list(X.columns),
    class_names=list(cancer.target_names),
    filled=True,
    rounded=True,
    fontsize=8,
    ax=axes[0],
)
axes[0].set_title("Decision Tree Rules (max_depth=3)")

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=cancer.target_names, cmap="Oranges", ax=axes[1]
)
axes[1].set_title("Confusion Matrix")

plt.tight_layout()
plt.show()
