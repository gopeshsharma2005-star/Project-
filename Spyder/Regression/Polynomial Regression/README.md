# Polynomial Regression

> **Category:** Linear Basis Extension (Non-Linear Regression)  
> **Runnable Script:** [`polynomial_regression.py`](./polynomial_regression.py)

---

## 1. What Is Polynomial Regression?
Polynomial Regression fits a **curved line** (parabola, cubic curve, etc.) to data by adding powers of the input feature ($x^2, x^3, \dots, x^d$) and then running ordinary Linear Regression on those expanded features.

## 2. Why Was It Developed?
Many natural and business trends bend rather than stay straight — for example, car fuel efficiency vs. speed, crop yield vs. fertilizer amount, or salary growth over seniority levels. A straight line underfits curved data badly.

## 3. How Does It Work Internally (Step by Step)?
1. Choose a polynomial degree $d$ (e.g., $d = 2$ or $d = 3$).
2. Transform each input $x$ into new columns $[x, x^2, \dots, x^d]$ using `PolynomialFeatures(degree=d)`.
3. Scale the generated columns (`StandardScaler`) because $x^{10}$ can be millions of times larger than $x$.
4. Fit standard `LinearRegression` on the expanded columns. (It is still *linear in the parameters* $\beta_0, \beta_1, \dots, \beta_d$, even though the curve is non-linear in $x$!)

## 4. Mathematical Intuition & Essential Formula
$$\hat{y} = \beta_0 + \beta_1 x + \beta_2 x^2 + \dots + \beta_d x^d$$

## 5. Important Parameters
- `degree` (`PolynomialFeatures`): Highest power $d$. Too low = underfitting; too high = wild wiggles (overfitting).
- `include_bias=False`: Avoids creating a duplicate column of `1`s since `LinearRegression` already fits an intercept.
- `interaction_only=False`: When `True`, creates only cross-terms ($x_1 x_2$) without powers ($x_1^2$).

## 6. When to Use It & When NOT to Use It
- **Use it when:** Scatter plots show a smooth curved trend across a small number of numeric features.
- **Do NOT use it when:** You have many features (degree 3 on 20 features explodes into 1,770 columns!), or you need to **extrapolate far beyond** the training range (high-degree polynomials shoot off to $\pm\infty$).

## 7. Assumptions & Limitations
- Assumes a smooth polynomial relationship within the observed input range.
- **Runge's phenomenon / Wild extrapolation:** High-degree curves oscillate wildly near the edges and blow up outside the training range.

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Modeling braking distance vs. car speed (physics gives a quadratic $v^2$ curve!).
- **Analogy:** Drawing a road on a map — a ruler (degree 1) cuts straight through mountains, a gentle flexible curve (degree 3) follows the real highway, while an overly bendy wire (degree 10) zig-zags into every single pothole.

## 9. Small Numerical Example
If $\hat{y} = 2 + 3x + x^2$:
- At $x = 1$: $\hat{y} = 2 + 3(1) + 1 = 6$
- At $x = 2$: $\hat{y} = 2 + 3(2) + 4 = 12$
- At $x = 3$: $\hat{y} = 2 + 3(3) + 9 = 20$  
Notice the jump grows from +6 to +8 — impossible for a straight line!

## 10. Python Implementation Walkthrough (`polynomial_regression.py`)
- Generates a reproducible 120-point cubic curve with Gaussian noise (`y = 0.5x^3 - 2x^2 + 3x + 10 + noise`).
- Splits 80/20 into train and test sets.
- Loops over degrees `[1, 2, 3, 10]` using a leak-free `Pipeline([PolynomialFeatures, StandardScaler, LinearRegression])`.
- Prints Train $R^2$, Test $R^2$, Test MAE, and Test RMSE for every degree, and plots Degree 1 vs. Degree 3 vs. Degree 10 side-by-side.

## 11. Output & What the Model Learned (Verified Run)

| Degree | Train $R^2$ | Test $R^2$ | Test MAE | Test RMSE | Interpretation |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `0.7743` | `0.7043` | `5.86` | `7.40` | **Underfitting** (straight line misses the cubic bend) |
| **2** | `0.7928` | `0.7944` | `4.82` | `6.17` | Better, still misses inflection |
| **3** | `0.9522` | `0.9474` | `2.63` | `3.12` | **Sweet spot** — matches true cubic shape |
| **10** | `0.9534` | `0.9418` | `2.76` | `3.29` | **Overfitting begins** (Train $R^2$ rises, Test $R^2$ drops) |

## 12. Overfitting, Underfitting & Bias-Variance
Polynomial Regression is the single clearest classroom visual of the **Bias-Variance Tradeoff**:
- Degree 1 → High Bias, Low Variance (underfits).
- Degree 3 → Low Bias, Low Variance (generalizes well).
- Degree 10 → Low Bias, High Variance (chases random noise; combine with **Ridge** to tame it!).

## 13. Model Evaluation & Interpretation
Never choose `degree` using **Train $R^2$** alone — notice Degree 10 has the highest Train $R^2$ (`0.9534`), yet performs *worse* on unseen Test data (`RMSE = 3.29` vs `3.12` for Degree 3). Always pick degree using a validation set or Cross-Validation.

## 14. Interview Questions & Answers

**Q1 (Beginner): Why is Polynomial Regression still called a "linear" model?**  
Because the equation is linear with respect to the *coefficients* ($\beta_0, \beta_1, \beta_2, \dots$), even though the input features ($x, x^2, x^3$) are non-linear.

**Q2 (Intermediate): How do you prevent a high-degree polynomial from overfitting?**  
Use Cross-Validation to pick a smaller degree, collect more data, or replace `LinearRegression` with `Ridge` (L2 regularization) inside the pipeline.

## 15. Practice Exercises
1. Add `degree=15` to `degrees` in `polynomial_regression.py` and observe what happens to Test RMSE.
2. Replace `LinearRegression()` with `Ridge(alpha=1.0)` for `degree=10` and see if Test RMSE improves.

<details>
<summary>Show Exercise Solutions</summary>

1. At `degree=15`, Test RMSE climbs further as the curve begins fitting individual noise spikes.
2. Adding `Ridge(alpha=1.0)` shrinks the noisy high-order coefficients (`x^7..x^10`) and stabilizes test performance.

</details>
