"""
K-Nearest Neighbors (KNN) Classification — Beginner-Friendly Implementation
===========================================================================
Classifies breast tumors (Malignant vs Benign) by letting the K closest
scaled training neighbors vote on the class label.

Run directly in Spyder (F5) or via terminal:
    python knn_classification.py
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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

# 5. Compare odd values of K (odd K avoids ties in binary voting!)
k_values = [1, 3, 5, 7, 9, 11, 15, 21]
rows = []
for k in k_values:
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=k, weights="distance")),
        ]
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    rows.append(
        {
            "K": k,
            "Accuracy": round(accuracy_score(y_test, pred), 4),
            "F1": round(f1_score(y_test, pred), 4),
            "ROC_AUC": round(roc_auc_score(y_test, prob), 4),
        }
    )

k_df = pd.DataFrame(rows)
print("\n=== CHOOSING K (ODD VALUES AVOID VOTING TIES) ===")
print(k_df.to_string(index=False))

# 6. Train final KNN classifier with best K
best_k = int(k_df.loc[k_df["F1"].idxmax(), "K"])
knn_model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=best_k, weights="distance")),
    ]
)
knn_model.fit(X_train, y_train)

y_pred = knn_model.predict(X_test)
y_prob = knn_model.predict_proba(X_test)[:, 1]

# 7. Evaluate model
print(f"\n=== FINAL KNN CLASSIFIER (K={best_k}, weights='distance') ===")
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score  : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC    : {average_precision_score(y_test, y_prob):.4f}")
print(f"Log Loss  : {log_loss(y_test, y_prob):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=cancer.target_names))

# 8. Visualize K Tuning Curve and Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(k_df["K"], k_df["Accuracy"], marker="o", label="Accuracy", color="steelblue")
axes[0].plot(k_df["K"], k_df["F1"], marker="s", label="F1-Score", color="crimson")
axes[0].axvline(best_k, color="gray", linestyle="--", label=f"Selected K={best_k}")
axes[0].set_title("KNN Classification: Accuracy & F1 vs K")
axes[0].set_xlabel("Number of Neighbors (K)")
axes[0].set_ylabel("Score")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=cancer.target_names, cmap="Purples", ax=axes[1]
)
axes[1].set_title(f"Confusion Matrix (K={best_k})")

plt.tight_layout()
plt.show()
