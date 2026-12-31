# Support Vector Machine (SVM) Classification

> **Category:** Maximum-Margin & Kernel Classification Algorithm  
> **Runnable Script:** [`svm_classification.py`](./svm_classification.py)

---

## 1. What Is a Support Vector Machine (SVM)?
SVM finds the dividing line (or hyperplane) between classes that maximizes the **safety cushion ("margin")** between the boundary and the closest data points from each class.

## 2. Why Was It Developed?
Many straight lines can separate two classes on training data, yet some sit dangerously close to the data points and fail on new test cases. SVM chooses the **widest possible street** separating the classes, AND uses the **Kernel Trick** to bend boundaries around non-linear shapes.

## 3. How Does It Work Internally (Step by Step)?
1. **Standardize features (`StandardScaler`)** so distances are balanced.
2. Search for the hyperplane $\mathbf{w}^T\mathbf{x} + b = 0$ that maximizes the margin $2 / \|\mathbf{w}\|$ while allowing controlled margin violations (`C` parameter — Soft Margin SVM).
3. If using a non-linear kernel (`rbf` or `poly`), compute similarities in a higher-dimensional space implicitly without explicitly building huge coordinate vectors (**Kernel Trick**).
4. Only the critical boundary points (**Support Vectors**) define the final model!
5. Wrap with `CalibratedClassifierCV(..., ensemble=False)` (recommended in Scikit-learn 1.9+) to get well-calibrated probabilities for ROC-AUC and Log Loss.

## 4. Mathematical Intuition & Essential Formula
Soft-Margin SVM optimization:

$$\min_{\mathbf{w}, b, \xi} \frac{1}{2}\|\mathbf{w}\|^2 + C\sum_{i=1}^{n}\xi_i \quad \text{subject to } y_i(\mathbf{w}^T\mathbf{x}_i + b) \ge 1 - \xi_i,\; \xi_i \ge 0$$

- Smaller $\|\mathbf{w}\|$ = wider margin (better generalization).
- $\xi_i$ = slack variable allowing noisy points inside the margin.

## 5. Important Parameters (`SVC`)
- `kernel`: `"linear"` (straight boundary), `"rbf"` (flexible curves), `"poly"` (polynomial boundaries).
- `C` (default `1.0`): Low `C` = wide, forgiving margin (higher bias); high `C` = strict narrow margin (risk of overfitting).
- `gamma` (for RBF/Poly): High `gamma` creates tight islands around points (overfitting risk).
- `class_weight="balanced"`: Useful for imbalanced datasets.

## 6. When to Use It & When NOT to Use It
- **Use it when:** Small-to-medium datasets with clear margins, high-dimensional feature spaces (e.g., 30–10,000 features like medical markers or text TF-IDF).
- **Do NOT use it when:** You have 100,000+ rows (kernel SVM training is slow: $O(n^2)$–$O(n^3)$ — use `LinearSVC` or LightGBM), or need direct probability outputs without calibration.

## 7. Assumptions & Limitations
- **Mandatory feature scaling (`StandardScaler`).**
- Raw `SVC` outputs signed margin distances (`decision_function`), not probabilities — calibration (`CalibratedClassifierCV`) is needed for Log Loss.

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Tumor classification, handwriting/OCR recognition, text sentiment/spam classification.
- **Analogy:** Building the **widest possible highway** between two rival neighborhoods without knocking down houses — the few houses right along the curb are the **Support Vectors**!

## 9. Small Numerical Example
If a point has decision score $\mathbf{w}^T\mathbf{x} + b = +2.4$, it sits far inside the positive side of the margin (confident Class 1). If the score is $+0.05$, it lies right next to the boundary (uncertain).

## 10. Python Implementation Walkthrough (`svm_classification.py`)
- Loads `load_breast_cancer` (569 rows, 30 features) with a stratified 80/20 split.
- Compares 5 kernel/`C` setups (`linear C=0.1`, `linear C=1.0`, `rbf C=1.0`, `rbf C=10.0`, `poly C=1.0`) inside `Pipeline([StandardScaler, CalibratedClassifierCV(SVC, ensemble=False)])`.
- Reports Support Vector count, Accuracy, F1, ROC-AUC, and Log Loss, then plots the Confusion Matrix and ROC curve.

## 11. Output & What the Model Learned (Verified Run)

| SVM Config | Support Vectors | Accuracy | F1 | ROC-AUC | Log Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `linear (C=0.1)` | 51 | `0.9825` | `0.9861` | `0.9937` | `0.0892` |
| **`linear (C=1.0)`** | **32** | **`0.9825`** | **`0.9861`** | **`0.9964`** | **`0.0783`** |
| `rbf (C=1.0)` | 97 | `0.9825` | `0.9861` | `0.9950` | `0.0839` |
| `rbf (C=10.0)` | 84 | `0.9737` | `0.9790` | `0.9957` | `0.0924` |
| `poly (C=1.0)` | 145 | `0.9737` | `0.9796` | `0.9954` | `0.1252` |

- **Insight:** `linear (C=1.0)` needed only **32 Support Vectors** out of 455 training rows (~7% of the data!) to achieve **98.25% Accuracy** and **0.9964 ROC-AUC**!

## 12. Overfitting, Underfitting & Bias-Variance
Notice how increasing RBF `C` from `1.0` to `10.0` slightly lowered Accuracy (`0.9825 → 0.9737`) — tightening the margin too much increases variance!

## 13. Model Evaluation & Interpretation
Look at **both** F1/ROC-AUC and **Support Vector count**: fewer support vectors with strong test AUC indicate a clean, well-generalized boundary.

## 14. Interview Questions & Answers

**Q1 (Beginner): What are "Support Vectors"?**  
They are the subset of training points closest to the decision boundary (or inside the margin). Deleting all other training points wouldn't change the SVM boundary at all!

**Q2 (Intermediate): Why did we use `CalibratedClassifierCV(SVC(), ensemble=False)` instead of `SVC(probability=True)`?**  
Starting in Scikit-learn 1.9, `SVC(probability=True)` is deprecated (scheduled for removal in 1.11); wrapping `SVC` in `CalibratedClassifierCV(..., ensemble=False)` is the modern, warning-free way to compute calibrated probabilities.

## 15. Practice Exercises
1. In `svm_classification.py`, change selection criterion from `idxmax("F1")` to `idxmin("Log_Loss")` so `linear (C=1.0)` is chosen.
2. Remove `StandardScaler()` temporarily and see how dramatically RBF SVM accuracy drops!

<details>
<summary>Show Exercise Solutions</summary>

1. Picking by lowest Log Loss selects `linear (C=1.0)` (`Log Loss = 0.0783`, `ROC-AUC = 0.9964`, only 32 support vectors).
2. Without `StandardScaler()`, features like `worst area` (`~1000+`) drown out features like `mean smoothness` (`~0.1`), sharply degrading RBF kernel similarity.

</details>
