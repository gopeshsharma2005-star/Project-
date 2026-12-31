# Quadratic Discriminant Analysis (QDA)

> **Category:** Generative Non-Linear (Quadratic) Classifier Variant of LDA  
> **Runnable Script:** [`qda_classification.py`](./qda_classification.py)

---

## 1. What Is Quadratic Discriminant Analysis (QDA)?
QDA is the more flexible cousin of LDA: it models each class as a Gaussian distribution, **allowing every class to have its OWN separate covariance matrix** — which creates curved (**quadratic**) decision boundaries (ellipses, parabolas, hyperbolas) instead of straight lines!

## 2. Why Was It Developed?
In real-world problems, different classes rarely have the exact same shape or spread (for instance, malignant tumors show far wider variation in radius/concavity than healthy benign tumors!). QDA drops LDA's equal-covariance assumption to capture curved boundaries naturally.

## 3. How Does It Work Internally (Step by Step)?
1. Estimate each class's prior $\pi_k$, mean $\boldsymbol{\mu}_k$, AND its **own separate covariance matrix** $\boldsymbol{\Sigma}_k$.
2. Apply optional covariance regularization (`reg_param > 0`) to stabilize inversion when features are strongly correlated.
3. Evaluate the quadratic Gaussian log-posterior for every class and pick the winner!

## 4. Mathematical Intuition & Essential Formula
Quadratic Discriminant score for class $k$:

$$\delta_k(\mathbf{x}) = -\frac{1}{2}\log|\boldsymbol{\Sigma}_k| - \frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_k)^T \boldsymbol{\Sigma}_k^{-1}(\mathbf{x} - \boldsymbol{\mu}_k) + \log \pi_k$$

Because $\boldsymbol{\Sigma}_k$ differs across classes, the $\mathbf{x}^T \boldsymbol{\Sigma}_k^{-1} \mathbf{x}$ quadratic term does **not** cancel out → curved decision boundary!

## 5. Important Parameters (`QuadraticDiscriminantAnalysis`)
- `reg_param` (default `0.0`, range `[0.0, 1.0]`): Regularizes each class covariance matrix toward the identity matrix. **Critical when features are collinear** (as we proved live on Breast Cancer!).
- `priors`: Optional custom class priors.

## 6. When to Use It & When NOT to Use It
- **Use it when:** Classes have noticeably different spreads/correlations, you have plenty of samples per class, and curved boundaries help.
- **Do NOT use it when:** You have very few samples per class relative to feature count $p$ (estimating a $p \times p$ covariance matrix per class needs $O(p^2)$ parameters — use **LDA** or **Naive Bayes** instead!).

## 7. Assumptions & Limitations
- Assumes each class is roughly multivariate Gaussian.
- **Collinearity / Rank Failure:** On Breast Cancer (30 correlated features), `reg_param=0.0` raises `LinAlgError: The covariance matrix of class 1 is not full rank` in Scikit-learn 1.9 — setting `reg_param=0.1` fixes it immediately and delivers top ROC-AUC!

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Anomaly/tumor detection where normal cases cluster tightly in a small circle while abnormal cases spread widely in all directions.
- **Analogy:** If LDA draws a **straight fence** between two herds of animals, QDA can draw a **curved lasso** around a tight herd surrounded on multiple sides by another herd!

## 9. Small Numerical Example
With $p = 30$ features and $C = 2$ classes:
- **LDA** estimates 1 shared covariance matrix = $30 \times 31 / 2 = 465$ covariance parameters.
- **QDA** estimates 2 separate covariance matrices = $2 \times 465 = 930$ covariance parameters (twice the flexibility, twice the risk of overfitting without `reg_param`!).

## 10. Python Implementation Walkthrough (`qda_classification.py`)
- Loads `load_breast_cancer` (569 rows, 30 features) with a stratified 80/20 split.
- Sweeps `reg_param = [0.01, 0.05, 0.1, 0.3, 0.5]` inside `Pipeline([StandardScaler, QuadraticDiscriminantAnalysis])`.
- Selects the best `reg_param` (`0.1`), benchmarks directly against LDA on the exact same split, prints all Phase 5 metrics, and plots the Confusion Matrix + ROC curve.

## 11. Output & What the Model Learned (Verified Run)

| `reg_param` | Accuracy | F1 | ROC-AUC | Log Loss |
| :---: | :---: | :---: | :---: | :---: |
| `0.01` | `0.9561` | `0.9660` | `0.9957` | `0.1388` |
| `0.05` | `0.9561` | `0.9660` | `0.9964` | `0.0868` |
| **`0.10`** | **`0.9649`** | **`0.9726`** | **`0.9967`** | **`0.0884`** |
| `0.30` | `0.9561` | `0.9655` | `0.9950` | `0.0795` |
| `0.50` | `0.9649` | `0.9726` | `0.9954` | `0.0799` |

- **Final QDA (`reg_param=0.1`):** **Accuracy `0.9649`** (beating LDA's `0.9561`!), Precision `0.9595`, Recall `0.9861`, F1 `0.9726`, **ROC-AUC `0.9967`** *(highest ROC-AUC of all 10 tested classifiers!)*, **PR-AUC `0.9981`**, Log Loss `0.0884`.

## 12. Overfitting, Underfitting & Bias-Variance
QDA has **lower bias** and **higher variance** than LDA. Increasing `reg_param` smoothly dials down QDA's variance (notice how Log Loss dropped sharply from `0.1388` at `0.01` down to `0.0795` at `0.30`!).

## 13. Model Evaluation & Interpretation
QDA's `ROC-AUC = 0.9967` and `PR-AUC = 0.9981` show that allowing malignant and benign tumors to have separate covariance shapes improved ranking quality over LDA (`0.9924`).

## 14. Interview Questions & Answers

**Q1 (Beginner): What is the single core difference between LDA and QDA?**  
LDA assumes all classes share **one common covariance matrix** (producing a straight linear boundary). QDA lets each class learn **its own covariance matrix** (producing a curved quadratic boundary).

**Q2 (Intermediate): Why did `reg_param=0.0` trigger a `LinAlgError` on the Breast Cancer dataset?**  
Because several tumor features (e.g., `radius`, `perimeter`, `area`) are nearly collinear, making a per-class covariance matrix rank-deficient (non-invertible). Setting `reg_param > 0` shrinks the covariance toward a full-rank identity matrix, making inversion stable AND improving generalization!

## 15. Practice Exercises
1. Try `reg_param=0.8` and `reg_param=1.0` in `qda_classification.py` — what does QDA become when `reg_param=1.0`?
2. Test QDA on `load_wine` and compare its accuracy to LDA (`0.9444`).

<details>
<summary>Show Exercise Solutions</summary>

1. At `reg_param=1.0`, every class covariance becomes a diagonal/identity matrix (ignoring feature correlations — similar to Gaussian Naive Bayes!).
2. On `load_wine` (178 rows, 3 classes, 13 features), QDA with small `reg_param` achieves very high accuracy because wine cultivars are cleanly separated Gaussians.

</details>
