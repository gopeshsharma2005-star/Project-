# Linear Discriminant Analysis (LDA)

> **Category:** Generative Linear Classifier & Supervised Dimensionality Reducer  
> **Runnable Script:** [`lda_classification.py`](./lda_classification.py)

---

## 1. What Is Linear Discriminant Analysis (LDA)?
LDA is **two tools in one**:
1. A **classifier** that models each class as a Gaussian (bell-shaped) cloud sharing the **same shape/covariance**, producing a clean straight decision boundary.
2. A **supervised dimensionality reducer** that projects high-dimensional data onto at most $C - 1$ axes (where $C$ is the number of classes) that **maximize separation between classes** while minimizing spread within each class!

## 2. Why Was It Developed?
Developed by Ronald Fisher (1936), LDA solves classification using Bayes' Theorem on Gaussian class distributions — working cleanly even when classes are well-separated (where unregularized Logistic Regression can become unstable) AND naturally handling multiclass problems (3+ classes).

## 3. How Does It Work Internally (Step by Step)?
1. Estimate the mean vector $\boldsymbol{\mu}_k$ and prior $\pi_k$ for each class $k$.
2. Estimate **one shared pooled covariance matrix** $\boldsymbol{\Sigma}$ across all classes.
3. Plug $\boldsymbol{\mu}_k, \boldsymbol{\Sigma}, \pi_k$ into Bayes' Theorem — the quadratic terms cancel out because $\boldsymbol{\Sigma}$ is shared, leaving a **linear decision boundary**!
4. For dimensionality reduction (`transform()`), solve the generalized eigenvalue problem maximizing $\frac{\text{Between-Class Variance}}{\text{Within-Class Variance}}$.

## 4. Mathematical Intuition & Essential Formula
Linear Discriminant score for class $k$:

$$\delta_k(\mathbf{x}) = \mathbf{x}^T \boldsymbol{\Sigma}^{-1}\boldsymbol{\mu}_k - \frac{1}{2}\boldsymbol{\mu}_k^T \boldsymbol{\Sigma}^{-1}\boldsymbol{\mu}_k + \log \pi_k$$

Predict whichever class $k$ has the highest $\delta_k(\mathbf{x})$!

## 5. Important Parameters (`LinearDiscriminantAnalysis`)
- `solver`: `"svd"` (default, great for many features), `"lsqr"`, or `"eigen"`.
- `shrinkage`: `"auto"` (only with `lsqr`/`eigen`) stabilizes covariance when features outnumber samples.
- `n_components`: Number of discriminant axes for `.transform()` (at most `min(n_features, n_classes - 1)`).

## 6. When to Use It & When NOT to Use It
- **Use it when:** Numeric features are roughly bell-shaped per class with similar spreads, multiclass classification, or supervised dimensionality reduction before visualization/modeling.
- **Do NOT use it when:** Different classes have completely different spreads/orientations (use **QDA** instead!), or boundaries are highly non-linear (use RBF SVM / Trees).

## 7. Assumptions & Limitations
1. Features within each class follow a multivariate Gaussian distribution.
2. **Equal covariance matrix across all classes** (violating this favors QDA).
3. At most $C - 1$ projected components (e.g., 2 classes → at most 1 axis; 3 Wine classes → at most 2 axes).

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Classifying 3 wine cultivars from 13 chemical tests and projecting them cleanly onto a 2D map, or face/biometric recognition ("Fisherfaces").
- **Analogy:** Looking for the exact camera angle to photograph 3 colored clusters of balloons so that in your 2D photo, the three colors overlap as little as possible!

## 9. Small Numerical Example
With 3 classes in the Wine dataset (`13` features), LDA compresses all 13 measurements into just `3 - 1 = 2` coordinates (`LD1`, `LD2`) while preserving **94.44% test classification accuracy**!

## 10. Python Implementation Walkthrough (`lda_classification.py`)
- Evaluates `Pipeline([StandardScaler, LinearDiscriminantAnalysis])` on `load_breast_cancer` (stratified 80/20 split) with full Phase 5 metrics.
- Bonus demo: projects the 3-class, 13-feature `load_wine` dataset onto 2 LDA axes (`LD1`, `LD2`) and plots both the Breast Cancer Confusion Matrix and the Wine 2D separation scatter plot!

## 11. Output & What the Model Learned (Verified Run)
- **Breast Cancer (Binary):** Accuracy `0.9561`, Precision `0.9467`, Recall `0.9861`, F1 `0.9660`, **ROC-AUC `0.9924`**, PR-AUC `0.9954`, **Log Loss `0.1012`**.
- **Bonus Wine (3-Class, 13 → 2 dimensions):** Test Accuracy **`0.9444`**.

## 12. Overfitting, Underfitting & Bias-Variance
Because all classes share a single covariance matrix, LDA estimates far fewer parameters than QDA — giving **lower variance** (less overfitting on small datasets) at the cost of higher bias if class shapes truly differ.

## 13. Model Evaluation & Interpretation
Compare LDA's **Accuracy (`0.9561`)** and **ROC-AUC (`0.9924`)** directly against **QDA (`Accuracy = 0.9649`, `ROC-AUC = 0.9967`)** — the slight improvement tells us Benign and Malignant tumors do have somewhat different covariance shapes!

## 14. Interview Questions & Answers

**Q1 (Beginner): How is LDA different from PCA?**  
PCA is **unsupervised** (ignores class labels and maximizes overall data variance). LDA is **supervised** (uses class labels to maximize separation *between* classes relative to spread *within* classes).

**Q2 (Intermediate): Why is the maximum number of LDA components equal to `n_classes - 1`?**  
Because $C$ class means lie inside an affine subspace of dimension at most $C - 1$, so the between-class scatter matrix has rank at most $C - 1$.

## 15. Practice Exercises
1. Try `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")` in `lda_classification.py` and check whether Breast Cancer Accuracy improves.
2. Compare a 2D PCA plot vs. the 2D LDA plot on `load_wine`.

<details>
<summary>Show Exercise Solutions</summary>

1. Shrinkage regularizes the pooled covariance matrix across the 30 correlated tumor features, often boosting Test Accuracy closer to Logistic Regression!
2. LDA separates the 3 Wine cultivars visibly more tightly than unsupervised PCA because LDA explicitly uses the wine labels.

</details>
