# Support Vector Regression (SVR)

> **Category:** Kernel-Based Regression Algorithm  
> **Runnable Script:** [`support_vector_regression.py`](./support_vector_regression.py)  
> **Preserved Original Scripts:** [`svr_house_price_prediction.py`](./svr_house_price_prediction.py) (runnable — fixed scaling & prediction input), [`svr_petrol_prediction.py`](./svr_petrol_prediction.py) *(requires `datasets/Petrol_Price_1_Year_Dataset.csv`)*, [`svr_salary_estimate.py`](./svr_salary_estimate.py) *(requires `datasets/SE.csv`)*

---

## 1. What Is Support Vector Regression (SVR)?
SVR fits a smooth line or curve surrounded by an **acceptable error margin ("epsilon tube")**. Errors *inside* the tube cost zero; SVR only focuses on keeping the curve as flat/smooth as possible while penalizing points that fall *outside* the tube.

## 2. Why Was It Developed?
Ordinary Least Squares tries to minimize every tiny residual — letting a few outliers pull the line dramatically. SVR ignores tiny noise inside $\pm\epsilon$ and uses the **Kernel Trick** (like RBF) to model curved, high-dimensional patterns smoothly on small-to-medium datasets.

## 3. How Does It Work Internally (Step by Step)?
1. **Scale input features (`StandardScaler`)** — mandatory for SVR!
2. Map inputs implicitly into a higher-dimensional space using a **kernel** (`linear`, `rbf`, or `poly`).
3. Fit the flattest curve such that as many points as possible stay within distance $\epsilon$ of the curve.
4. Only the points on or outside the tube boundary — called **Support Vectors** — determine the final curve.

## 4. Mathematical Intuition & Essential Formula
SVR minimizes:

$$\frac{1}{2}\|\mathbf{w}\|^2 + C \sum_{i=1}^{n} \max\left(0,\; |y_i - \hat{y}_i| - \epsilon\right)$$

- $\frac{1}{2}\|\mathbf{w}\|^2$: Keeps the model smooth/flat (prevents overfitting).
- $C$: Controls how strictly points outside the $\epsilon$-tube are penalized.
- $\epsilon$ (`epsilon`): Half-width of the "no-penalty" tolerance tube.

RBF (Gaussian) kernel similarity:

$$K(\mathbf{x}_i, \mathbf{x}_j) = \exp\left(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2\right)$$

## 5. Important Parameters (`SVR`)
- `kernel`: `"rbf"` (default, flexible curves), `"linear"` (straight hyperplane), `"poly"` (polynomial curves).
- `C` (default `1.0`): Regularization tradeoff. Larger `C` fits training points more tightly (risk of overfitting); smaller `C` allows a smoother curve.
- `epsilon` (default `0.1`): Width of the zero-penalty tube around predictions.
- `gamma` (default `"scale"`): Controls how localized each RBF bump is.

## 6. When to Use It & When NOT to Use It
- **Use it when:** You have a small-to-medium dataset (<10,000 rows), continuous numeric features, and suspected smooth non-linear patterns.
- **Do NOT use it when:** You have 100,000+ rows (training scales roughly $O(n^2)$ to $O(n^3)$ — use Gradient Boosting / LightGBM instead), or you need simple human-readable coefficients.

## 7. Assumptions & Limitations
- **Mandatory feature scaling:** Without `StandardScaler`, default RBF `SVR()` fails badly on real-world scales!
- Sensitive to hyperparameter tuning (`C`, `gamma`, `epsilon`) — default `C=1.0` often underfits when `y` has large numerical scale (e.g., `25–346` in Diabetes!).

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Predicting clinical disease progression, energy load, or material strength from small lab datasets.
- **Analogy:** Laying a **flexible garden hose** of width $2\epsilon$ through a field of pegs — you don't care where pegs sit inside the hose, only about bending the hose gently enough to cover as many pegs as possible.

## 9. Small Numerical Example
Suppose $\epsilon = 2.0$ and the model predicts $\hat{y} = 50$:
- Actual $y = 51.5$: error is $1.5 \le 2.0$ → **penalty = 0** (inside the tube!).
- Actual $y = 55.0$: error is $5.0 > 2.0$ → **penalty = $C \times (5.0 - 2.0) = 3C$** (this point becomes a Support Vector).

## 10. Python Implementation Walkthrough (`support_vector_regression.py`)
- Loads `load_diabetes` (442 rows, 10 features) and splits 80/20.
- Compares 5 kernel/`C` configurations (`linear C=1`, `linear C=10`, `rbf C=10`, `rbf C=50`, `poly C=10`) inside `Pipeline([StandardScaler, SVR])`.
- Prints support vector count, MAE, RMSE, and $R^2$ for each, then evaluates and plots the top model.

## 11. Output & What the Model Learned (Verified Run)

| SVR Config | Support Vectors | Test MAE | Test RMSE | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| `linear (C=1.0)` | 353 | `43.34` | `54.22` | `0.4451` |
| `linear (C=10.0)` | 353 | `43.50` | `54.96` | `0.4299` |
| `rbf (C=10.0)` | 352 | `41.32` | `51.79` | `0.4937` |
| **`rbf (C=50.0)`** | **351** | **`39.14`** | **`50.12`** | **`0.5260`** |
| `poly (C=10.0)` | 352 | `49.33` | `61.24` | `0.2922` |

- **Best SVR (`rbf, C=50.0`):** **Test $R^2 = 0.5260$**, **Adjusted $R^2 = 0.4652$**, **MAE = `39.14`**, **RMSE = `50.12`** — the **highest Test $R^2$ of all 12 core regression models tested on the Diabetes dataset!**

## 12. Overfitting, Underfitting & Bias-Variance
- Small `C` + small `gamma` → overly smooth curve (**underfitting / high bias**).
- Huge `C` + huge `gamma` → spiky curve memorizing training points (**overfitting / high variance**).

## 13. Model Evaluation & Interpretation
Notice how tuning `C` from default `1.0` to `50.0` (matching the target scale `25–346`) unlocked SVR's accuracy (`R2 = 0.5260` vs. Linear Regression `0.4526`). Also notice why `epsilon=0.1` made almost every point (351/353) a support vector — increasing `epsilon` to `10` creates a sparser model!

## 14. Interview Questions & Answers

**Q1 (Beginner): Why did unscaled SVR fail in the original `House Price` script?**  
Because the RBF kernel computes $\exp(-\gamma \|x_i - x_j\|^2)$. When house sizes are 800–1700, squared differences are huge (~100,000+), making the kernel output collapse toward 0 unless `StandardScaler` is applied first!

**Q2 (Intermediate): What does `epsilon` control in SVR?**  
It sets the half-width of the error-insensitive tube. Larger `epsilon` ignores more small errors, produces fewer support vectors, and creates a flatter (higher-bias, lower-variance) regression curve.

## 15. Practice Exercises
1. Try `SVR(kernel="rbf", C=50.0, epsilon=10.0)` in `support_vector_regression.py` — how many Support Vectors drop out, and what happens to Test $R^2$?
2. Test `C=500.0` to see when RBF SVR starts overfitting the training set.

<details>
<summary>Show Exercise Solutions</summary>

1. Increasing `epsilon` from `0.1` to `10.0` widens the tolerance tube so points within ±10 units of the curve no longer act as support vectors, reducing model size while maintaining strong accuracy.
2. Very large `C` (e.g., `500+`) pushes Train $R^2$ much higher while Test RMSE begins climbing back up.

</details>
