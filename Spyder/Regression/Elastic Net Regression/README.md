# Elastic Net Regression (L1 + L2 Regularization)

> **Category:** Regularized Linear Regression Variant (Combined L1 + L2 Penalty)  
> **Runnable Script:** [`elastic_net_regression.py`](./elastic_net_regression.py)

---

## 1. What Is Elastic Net Regression?
Elastic Net combines **both Lasso (L1) and Ridge (L2)** penalties into one model, giving you a tunable mix of automatic feature selection and stable shrinkage for correlated features.

## 2. Why Was It Developed?
Pure Lasso struggles when multiple features are strongly correlated (it randomly picks one and drops the rest) or when there are more features than rows ($p > n$). Elastic Net fixes this by adding a Ridge component that keeps correlated groups together while still zeroing out truly useless features.

## 3. How Does It Work Internally (Step by Step)?
1. Standardize all input features (`StandardScaler`).
2. Choose total penalty strength `alpha` and mixing ratio `l1_ratio` (between `0` and `1`).
3. Minimize MSE + weighted L1 penalty + weighted L2 penalty via coordinate descent.

## 4. Mathematical Intuition & Essential Formula
$$\text{Loss}_{\text{ElasticNet}} = \frac{1}{2n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \cdot \rho \sum_{j=1}^{p}|\beta_j| + \frac{\alpha(1-\rho)}{2}\sum_{j=1}^{p}\beta_j^2$$

where $\rho$ is `l1_ratio`:
- $\rho = 1 \implies$ pure **Lasso**
- $\rho = 0 \implies$ pure **Ridge**
- $0 < \rho < 1 \implies$ **Elastic Net** blend

## 5. Important Parameters (`ElasticNet`)
- `alpha`: Overall strength of regularization.
- `l1_ratio` (default `0.5`): Balance between L1 (feature selection) and L2 (grouped shrinkage).
- `max_iter`: Increase to `10000` if needed for convergence.

## 6. When to Use It & When NOT to Use It
- **Use it when:** You have many features, several of them are correlated, AND you still want some irrelevant features shrunk to zero.
- **Do NOT use it when:** You only have 2–3 clean uncorrelated features (plain Linear Regression is simpler), or relationships are strongly non-linear.

## 7. Assumptions & Limitations
- Assumes linear relationships after preprocessing.
- Requires tuning **two** hyperparameters (`alpha` and `l1_ratio`) instead of one.
- Requires `StandardScaler`.

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Predicting property prices or gene expression where groups of correlated features matter together while dozens of noisy columns don't.
- **Analogy:** A smart sports coach who cuts players who don't contribute at all (Lasso) while balancing minutes fairly among a pair of equally talented teammates (Ridge).

## 9. Small Numerical Example
With `alpha = 1.0` and `l1_ratio = 0.8`:
- 80% of the penalty acts like Lasso (encouraging zeros).
- 20% acts like Ridge (stabilizing correlated pairs like `s1` and `s2`).

## 10. Python Implementation Walkthrough (`elastic_net_regression.py`)
- Loads `load_diabetes` (442 rows, 10 features) and splits 80/20.
- Evaluates 6 `(alpha, l1_ratio)` combinations in a leak-free `Pipeline([StandardScaler, ElasticNet])`.
- Trains the top configuration (`alpha=1.0, l1_ratio=0.9`), prints full regression metrics + coefficients, and plots Actual vs. Predicted alongside the standardized weights.

## 11. Output & What the Model Learned (Verified Run)
- **Best configuration tested:** `alpha = 1.0`, `l1_ratio = 0.9`
- **Test MAE:** `42.96` | **Test MSE:** `2822.31` | **Test RMSE:** `53.13`
- **Test $R^2$:** `0.4673` | **Adjusted $R^2$:** `0.3990`
- **Comparison on the exact same split:** OLS (`0.4526`) < Ridge (`0.4610`) < **Elastic Net (`0.4673`)** < Lasso (`0.4717`), while keeping correlated `s1`/`s2` smoothly balanced (`-3.72` and `-2.92`) instead of exploding to `-44.45`!

## 12. Overfitting, Underfitting & Bias-Variance
Elastic Net gives finer control over the bias-variance knob than Ridge or Lasso alone — `alpha` controls total bias/variance tradeoff, and `l1_ratio` controls sparsity vs. grouping.

## 13. Model Evaluation & Interpretation
Compare Elastic Net against Ridge and Lasso on the exact same train/test split (or CV folds) using RMSE, MAE, and Adjusted $R^2$.

## 14. Interview Questions & Answers

**Q1 (Beginner): What does `l1_ratio=0.5` mean in Elastic Net?**  
It applies an equal 50/50 mix of Lasso (L1) and Ridge (L2) regularization.

**Q2 (Intermediate): When would you prefer Elastic Net over plain Lasso?**  
When features are grouped and correlated (or when $p > n$). Lasso can select at most $n$ features and picks arbitrarily among correlated predictors; Elastic Net overcomes both limits.

## 15. Practice Exercises
1. Add `(alpha=2.0, l1_ratio=0.95)` to `configs` in `elastic_net_regression.py` — how many features become zero?
2. Try `ElasticNetCV(l1_ratio=[0.1, 0.5, 0.8, 0.95], cv=5, random_state=42)` inside the Pipeline.

<details>
<summary>Show Exercise Solutions</summary>

1. Higher `alpha` + `l1_ratio=0.95` drives weak features (`age`, `s2`, `s4`) to exact zero just like Lasso.
2. `ElasticNetCV` automatically performs cross-validated grid search over both `alpha` and `l1_ratio` on `X_train` only.

</details>
