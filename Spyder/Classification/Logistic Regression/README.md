# Logistic Regression

> **Category:** Core Linear Classification Algorithm  
> **Runnable Script:** [`logistic_regression.py`](./logistic_regression.py)

---

## 1. What Is Logistic Regression?
Despite having "Regression" in its name, Logistic Regression is a **classification algorithm**. It predicts the **probability** (between `0` and `1`) that a sample belongs to a class (for example, Benign vs. Malignant tumor, Spam vs. Not Spam), then converts that probability into a class label using a threshold (default `0.5`).

## 2. Why Was It Developed?
If you try using plain Linear Regression for 0/1 classification, predictions shoot below `0` and above `1`, and a single far-away point shifts the decision threshold wildly. Logistic Regression passes the linear score through the **Sigmoid (S-curve)** function so outputs stay strictly valid probabilities in `(0, 1)`.

## 3. How Does It Work Internally (Step by Step)?
1. Compute a linear score $z = w_0 + w_1 x_1 + \dots + w_p x_p$.
2. Squash $z$ through the Sigmoid function $\hat{p} = \sigma(z) \in (0, 1)$.
3. Measure how wrong the predicted probabilities are using **Log Loss (Binary Cross-Entropy)**.
4. Optimize weights $\mathbf{w}$ (with L2 regularization by default in Scikit-learn) to minimize Log Loss.
5. Predict Class `1` if $\hat{p} \ge 0.5$, otherwise Class `0`.

## 4. Mathematical Intuition & Essential Formula
Sigmoid function:

$$\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = \mathbf{w}^T\mathbf{x} + b$$

Binary Cross-Entropy (**Log Loss**):

$$\text{Log Loss} = -\frac{1}{n}\sum_{i=1}^{n}\Big[y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i)\Big]$$

Notice: if the true class is $1$ and the model confidently predicts $\hat{p} = 0.01$, $-\log(0.01) = 4.6$ — a massive penalty!

## 5. Important Parameters (`LogisticRegression`)
- `C` (default `1.0`): **Inverse** regularization strength (`1 / alpha`). Smaller `C` = stronger regularization (simpler boundary); larger `C` = weaker regularization.
- `class_weight` (default `None`; set `"balanced"` when classes are imbalanced).
- `max_iter` (default `100`, often raised to `1000`): Maximum optimization steps.

## 6. When to Use It & When NOT to Use It
- **Use it when:** You want a fast, interpretable, well-calibrated probability baseline for binary or multiclass classification.
- **Do NOT use it when:** Class boundaries are heavily curved or XOR-like (use RBF SVM, Random Forest, or Gradient Boosting).

## 7. Assumptions & Limitations
- Assumes a linear relationship between features and the **log-odds** of the positive class.
- Sensitive to unscaled features (when regularized) and severe multicollinearity.

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Medical diagnosis (benign vs. malignant tumors), credit default probability, email spam filtering.
- **Analogy:** A weather forecaster giving an **85% chance of rain** (probability) — you decide to carry an umbrella if your personal threshold is ≥ 50% (or ≥ 20% if you really hate getting wet!).

## 9. Small Numerical Example
Suppose $z = 2.0$. Then:
$$\hat{p} = \frac{1}{1 + e^{-2.0}} = \frac{1}{1 + 0.135} \approx 0.881 \text{ (88.1\% chance of Class 1)}$$
Since $0.881 \ge 0.5$, the predicted class is `1`.

## 10. Python Implementation Walkthrough (`logistic_regression.py`)
- Loads Scikit-learn's `load_breast_cancer` (569 rows, 30 features; 62.7% benign, 37.3% malignant).
- Performs a **stratified** 80/20 split (`stratify=y`) so train and test sets preserve the exact class balance.
- Wraps `StandardScaler()` + `LogisticRegression(C=1.0, max_iter=1000)` in a leak-free `Pipeline`.
- Evaluates Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Log Loss, Confusion Matrix, and top coefficients, and plots Confusion Matrix + ROC + PR curves.

## 11. Output & What the Model Learned (Verified Run)
- **Accuracy:** `0.9825` (112/114 test tumors classified correctly — only 1 FP and 1 FN!)
- **Precision:** `0.9861` | **Recall:** `0.9861` | **F1-Score:** `0.9861`
- **ROC-AUC:** `0.9954` | **PR-AUC:** `0.9971` | **Log Loss:** `0.0777` *(lowest Log Loss of all 10 classifiers tested!)*
- **Top Features:** Negative coefficients on `worst texture` (`-1.26`), `radius error` (`-1.08`), `worst concave points` (`-0.95`), `worst area` (`-0.95`) — meaning larger, rougher, more concave tumors strongly push the prediction toward **Malignant (0)**!

## 12. Overfitting, Underfitting & Bias-Variance
Logistic Regression has relatively **low variance** thanks to its linear decision boundary and default L2 regularization (`C=1.0`). Setting `C` too small (e.g., `0.001`) causes underfitting; setting `C` huge (e.g., `10000`) on noisy high-dimensional data can overfit.

## 13. Model Evaluation & Class Imbalance
In medical diagnosis, **Recall** on the Malignant class is critical because missing a malignant tumor (False Negative) is far more dangerous than flagging a benign tumor for a second test (False Positive). Here Malignant Recall is `0.98` (41/42 caught!). On imbalanced datasets (e.g., 99% normal / 1% fraud), a model that always predicts "normal" gets **99% Accuracy** while being totally useless — always check **Precision, Recall, F1, and PR-AUC**!

## 14. Interview Questions & Answers

**Q1 (Beginner): Why don't we use Mean Squared Error (MSE) as the loss function for Logistic Regression?**  
Because MSE combined with the Sigmoid function creates a bumpy, **non-convex** loss surface with local minima, whereas Binary Cross-Entropy (Log Loss) is strictly **convex** with one guaranteed global minimum!

**Q2 (Intermediate): How do you tune Logistic Regression when missing positive cases is very costly?**  
Lower the classification probability threshold below `0.5` (e.g., `0.3` using the PR/ROC curve) and/or set `class_weight="balanced"`.

## 15. Practice Exercises
1. Change `C=1.0` to `C=0.01` and `C=100.0` in `logistic_regression.py` and compare Log Loss and Accuracy.
2. Adjust the decision threshold for Malignant (`1 - y_prob >= 0.30`) and observe how Malignant Recall vs. Precision changes.

<details>
<summary>Show Exercise Solutions</summary>

1. `C=0.01` increases regularization (slightly higher Log Loss / underfitting); `C=100.0` relaxes regularization and can slightly increase Log Loss on extreme test points.
2. Lowering the malignant threshold catches the final missed malignant case (Recall → 1.00) at the cost of a small number of extra false alarms (slightly lower Precision).

</details>
