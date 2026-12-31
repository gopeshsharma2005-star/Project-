# Lasso Regression (L1 Regularization)

> **Category:** Regularized Linear Regression Variant (L1 Penalty / Feature Selection)  
> **Runnable Script:** [`lasso_regression.py`](./lasso_regression.py)

---

## 1. What Is Lasso Regression?
Lasso (**Least Absolute Shrinkage and Selection Operator**) is Linear Regression with an **L1 penalty** that shrinks weak or redundant feature weights **all the way to exact zero**, automatically selecting only the most useful features.

## 2. Why Was It Developed?
When datasets contain many irrelevant or duplicate columns, Ridge keeps *all* of them with small weights. Lasso solves both overfitting AND model simplicity by zeroing out unimportant features completely.

## 3. How Does It Work Internally (Step by Step)?
1. Standardize all input features (`StandardScaler`).
2. Minimize MSE plus $\alpha$ times the sum of **absolute values** of coefficients (using coordinate descent).
3. Because the absolute-value penalty pushes small weights toward zero at a constant rate $\pm\alpha$, weak features hit exact `0.0` and drop out of the equation.

## 4. Mathematical Intuition & Essential Formula
$$\text{Loss}_{\text{Lasso}} = \frac{1}{2n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} |\beta_j|$$

## 5. Important Parameters (`Lasso`)
- `alpha` (default `1.0`): L1 penalty strength. Higher `alpha` = more zeroed features (sparser model).
- `max_iter` (default `1000`): Coordinate descent iterations; increase (e.g., `10000`) if you see a convergence warning.

## 6. When to Use It & When NOT to Use It
- **Use it when:** You suspect only a subset of features truly matter and you want a sparse, easy-to-explain model.
- **Do NOT use it when:** Groups of correlated features are *all* genuinely important — Lasso tends to arbitrarily keep one and drop its twin (use **Elastic Net** or **Ridge** instead).

## 7. Assumptions & Limitations
- Assumes linear additive effects.
- **Unstable selection under high correlation:** If `s1` and `s2` are 90% correlated, Lasso may drop one arbitrarily across different splits.
- Requires `StandardScaler` so all features are penalized equally.

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Selecting the top 10 most informative genes out of 1,000 lab markers to predict disease risk.
- **Analogy:** Packing a suitcase with a strict weight budget — instead of cutting half of every item (Ridge), Lasso leaves unnecessary gadgets at home completely (weight = 0) and packs only the essentials.

## 9. Small Numerical Example
Imagine 3 features with unregularized weights `[25.0, 14.0, 0.8]` and strong L1 penalty. The tiny weight `0.8` doesn't reduce MSE enough to pay its `alpha * |0.8|` cost, so Lasso sets it strictly to `0.0`, keeping only the top 2 predictors!

## 10. Python Implementation Walkthrough (`lasso_regression.py`)
- Loads `load_diabetes` (10 features) and splits 80/20.
- Sweeps `alphas = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]` inside a leak-free `Pipeline([StandardScaler, Lasso])`.
- Prints active vs. zeroed feature counts at every `alpha`, selects the best `alpha` (`2.0`), lists Kept vs. Dropped features, and plots coefficients + sparsity curve.

## 11. Output & What the Model Learned (Verified Run)
- **At `alpha = 0.1`:** 10/10 features active (`Test R2 = 0.4555`, `RMSE = 53.71`)
- **At `alpha = 2.0` (Best):** **7 features kept, 3 dropped (`age`, `s2`, `s4` = `0.000`)** -> **Test $R^2$ rose to `0.4717`**, **Adjusted $R^2 = 0.4040$**, **MAE = `42.84`**, **RMSE = `52.90`**!
- **At `alpha = 20.0`:** Only 3 features left -> underfitting (`Test R2` drops to `0.3669`).
- **Key takeaway:** Dropping `s2`, `age`, and `s4` actually *beat* both OLS (`0.4526`) and Ridge (`0.4610`) with a simpler 7-feature model!

## 12. Overfitting, Underfitting & Bias-Variance
Increasing `alpha` steadily lowers variance (by removing noisy features) up to `alpha=2.0`, after which removing genuinely useful features (`bp`, `s3`) increases bias and causes underfitting.

## 13. Model Evaluation & Interpretation
Evaluate Lasso by checking **both** predictive accuracy (`RMSE`, `R2`, `Adjusted R2`) and **sparsity** (how many features were zeroed out cleanly).

## 14. Interview Questions & Answers

**Q1 (Beginner): What is the main difference between Ridge and Lasso?**  
Ridge uses an L2 penalty ($\sum \beta_j^2$) and shrinks weights close to zero without removing features. Lasso uses an L1 penalty ($\sum |\beta_j|$) and drives weak weights to exact zero, performing feature selection.

**Q2 (Intermediate): Geometrically, why does Lasso produce exact zeros while Ridge does not?**  
The L1 constraint region is a **diamond** (with sharp corners lying directly on the coordinate axes), whereas the L2 region is a smooth circle. The MSE error ellipses frequently hit the diamond's corners first — where one or more coefficients equal exactly zero.

## 15. Practice Exercises
1. Try `LassoCV(cv=5, random_state=42)` inside the Pipeline to automatically pick `alpha` using 5-fold cross-validation.
2. Inspect which 3 features remain active at `alpha=20.0`.

<details>
<summary>Show Exercise Solutions</summary>

1. `Pipeline([("scaler", StandardScaler()), ("lasso", LassoCV(cv=5, random_state=42))])` selects `alpha` without peeking at `X_test`.
2. At `alpha=20.0`, the strongest predictors (`bmi`, `s5`, and `bp`) are the last ones to survive.

</details>
