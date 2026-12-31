# K-Nearest Neighbors (KNN) Classification

> **Category:** Instance-Based, Non-Parametric Classifier  
> **Runnable Script:** [`knn_classification.py`](./knn_classification.py)

---

## 1. What Is KNN Classification?
KNN Classification classifies a new data point by finding its **$K$ closest neighbors** in the scaled training set and taking a **majority vote** (or distance-weighted vote) of their class labels.

## 2. Why Was It Developed?
KNN makes zero assumptions about whether class boundaries are straight lines or bell curves — it adapts automatically to complex, irregular boundaries wherever points of the same class cluster together.

## 3. How Does It Work Internally (Step by Step)?
1. Scale all features (`StandardScaler`) and store training points in memory.
2. For a new sample, compute Euclidean distance to all training rows.
3. Select the $K$ closest neighbors.
4. Count votes (`weights="uniform"`) or weight each vote by $1/\text{distance}$ (`weights="distance"`).
5. Output the winning class (and class vote fraction as probability).

## 4. Mathematical Intuition & Essential Formula
Euclidean distance:

$$d(\mathbf{x}, \mathbf{x}_i) = \sqrt{\sum_{j=1}^{p}(x_j - x_{ij})^2}$$

Predicted class:

$$\hat{y} = \arg\max_{c} \sum_{i \in N_K(\mathbf{x})} w_i \cdot \mathbb{I}(y_i = c)$$

## 5. Important Parameters (`KNeighborsClassifier`)
- `n_neighbors` ($K$): Use **odd values** (`3, 5, 7, 9...`) in binary classification to avoid 50/50 voting ties!
- `weights`: `"uniform"` vs. `"distance"`.
- `metric` / `p`: `p=2` (Euclidean) or `p=1` (Manhattan).

## 6. When to Use It & When NOT to Use It
- **Use it when:** Small-to-medium clean numeric datasets where local clusters represent classes well.
- **Do NOT use it when:** You have millions of rows (slow inference), 100+ noisy features (Curse of Dimensionality), or unscaled features.

## 7. Assumptions & Limitations
- **Requires feature scaling (`StandardScaler`).**
- Imbalanced classes can dominate voting when $K$ is large unless `weights="distance"` is used.
- Predicted probabilities are coarse (with $K=3$, probabilities jump in rough thirds), leading to higher Log Loss than Logistic Regression.

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Recommending movies/products based on similar users, or classifying tumor cell measurements based on nearest confirmed biopsy cases.
- **Analogy:** *"Tell me who your 5 closest friends are, and I'll guess what hobbies you enjoy."*

## 9. Small Numerical Example
For a new tumor, the $K=3$ closest scaled biopsies are `[Benign, Benign, Malignant]`. Majority vote = **Benign** (2 out of 3 votes = 66.7% probability).

## 10. Python Implementation Walkthrough (`knn_classification.py`)
- Loads `load_breast_cancer` (569 rows, 30 features) with a stratified 80/20 split.
- Evaluates odd $K \in \{1, 3, 5, 7, 9, 11, 15, 21\}$ inside `Pipeline([StandardScaler, KNeighborsClassifier(weights="distance")])`.
- Selects the best $K$ (`3`), prints Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Log Loss, and plots the K-tuning curve + Confusion Matrix.

## 11. Output & What the Model Learned (Verified Run)
- **`K=1`:** Accuracy `0.9386`, F1 `0.9510` (sensitive to single noisy neighbors)
- **Best Selected (`K=3, weights='distance'`):** **Accuracy `0.9825`**, Precision `0.9730`, **Recall `1.0000`** (72/72 benign caught!), **F1 `0.9863`**, ROC-AUC `0.9831`, PR-AUC `0.9819`, Log Loss `0.3838`.
- **Insight:** Notice that while `K=3` tied Logistic Regression on Accuracy (`0.9825`), `K=9` had an even higher **ROC-AUC (`0.9934`)** because more neighbors produce smoother probability rankings!

## 12. Overfitting, Underfitting & Bias-Variance
- **$K=1$:** 100% training accuracy, jagged boundaries (**high variance / overfitting**).
- **Large $K$:** Smooth boundary, eventually predicting the majority class everywhere (**high bias / underfitting**).

## 13. Model Evaluation & Interpretation
Notice KNN's Log Loss (`0.3838`) is noticeably worse than Logistic Regression (`0.0777`) despite identical Accuracy (`0.9825`) — because a single confident wrong vote among 3 neighbors yields probability `0.0` or `1.0`, incurring a steep Log Loss penalty!

## 14. Interview Questions & Answers

**Q1 (Beginner): Why do we usually choose an odd number for $K$ in binary classification?**  
To prevent exact 50/50 voting ties between the two classes.

**Q2 (Intermediate): Why is KNN's Log Loss higher than Logistic Regression even when Accuracy is the same?**  
Because with small $K$ (e.g., `K=3`), probability estimates are discrete and uncalibrated — if all 3 neighbors belong to the wrong class, predicting probability `0.0` gets heavily penalized by Log Loss.

## 15. Practice Exercises
1. Compare `K=3` vs. `K=9` Log Loss in `knn_classification.py`.
2. Switch `metric="manhattan"` (`p=1`) and compare Test Accuracy and F1.

<details>
<summary>Show Exercise Solutions</summary>

1. Larger `K=9` produces much smoother probability estimates, lowering Log Loss and raising ROC-AUC to `0.9934`.
2. Manhattan distance (`p=1`) often performs competitively or slightly better than Euclidean distance in higher-dimensional spaces (like 30 features).

</details>
