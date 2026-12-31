# Simple Linear Regression

> **Category:** Core Supervised Regression Algorithm  
> **Runnable Script:** [`simple_linear_regression.py`](./simple_linear_regression.py)  
> **Preserved Original Scripts:** [`house_price_prediction.py`](./house_price_prediction.py) (runnable), [`petrol_price_prediction.py`](./petrol_price_prediction.py) *(requires `datasets/Petrol_Price_1_Year_Dataset.csv`)*, [`salary_experience_prediction.py`](./salary_experience_prediction.py) *(requires `datasets/SE.csv`)*

---

## 1. What Is Simple Linear Regression?
Simple Linear Regression finds the **single best straight line** through data points to predict a continuous number ($y$) from **one** input feature ($x$).

## 2. Why Was It Developed?
Before machine learning, statisticians needed a fast, interpretable way to quantify how one variable changes with another (for example, how much a person's height predicts their child's height, or how house size predicts price) and forecast unseen values.

## 3. How Does It Work Internally (Step by Step)?
1. Plot every training pair $(x_i, y_i)$.
2. Consider a straight line $\hat{y}_i = m x_i + c$ with slope $m$ and intercept $c$.
3. Measure the **residual (error)** for every point: $e_i = y_i - \hat{y}_i$.
4. Square every error and add them up (**Ordinary Least Squares / OLS**).
5. Choose the exact $(m, c)$ that makes the sum of squared errors as small as possible.

## 4. Mathematical Intuition & Essential Formula
$$\hat{y} = m x + c$$

The OLS loss function minimized during training is Mean Squared Error:

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

The closed-form optimal slope and intercept are:

$$m = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}, \qquad c = \bar{y} - m\bar{x}$$

## 5. Important Parameters (`LinearRegression`)
- `fit_intercept` (default `True`): Whether to learn the intercept $c$. Keep `True` unless you know the true line must pass through $(0, 0)$.
- `positive` (default `False`): Forces the slope to be non-negative when domain physics requires it.

## 6. When to Use It & When NOT to Use It
- **Use it when:** You have one continuous input feature, the scatter plot looks roughly linear, and you want a fast, explainable baseline.
- **Do NOT use it when:** The relationship is curved (use Polynomial Regression or Tree/SVR models), multiple features drive the outcome (use Multiple Linear Regression), or severe outliers dominate the data.

## 7. Assumptions & Limitations
1. **Linearity:** True relationship between $x$ and $y$ is a straight line.
2. **Independence:** Observations do not depend on one another.
3. **Homoscedasticity:** Residual spread stays roughly constant across all predicted values.
4. **Normality of residuals:** Errors are roughly bell-shaped (mainly important for statistical confidence intervals).
5. **Limitation:** Sensitive to outliers because errors are squared.

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Predicting electricity bill from monthly kilowatt-hours consumed, or diabetes progression from BMI.
- **Analogy:** Stretching a rubber band across pins on a board — every pin pulls the band toward itself, and the line settles where the total pulling tension (squared distance) is smallest.

## 9. Small Numerical Example
Suppose 3 houses have sizes $x = [1000, 1200, 1400]$ sq ft and prices $y = [40, 48, 56]$ Lakhs.  
Mean $\bar{x} = 1200$, mean $\bar{y} = 48$.  
Every +200 sq ft adds +8 Lakhs, so $m = 8 / 200 = 0.04$ Lakhs/sq ft, and $c = 48 - 0.04(1200) = 0$.  
For a 2200 sq ft house: $\hat{y} = 0.04 \times 2200 + 0 = 88$ Lakhs.

## 10. Python Implementation Walkthrough (`simple_linear_regression.py`)
- **Steps 1–5:** Imports libraries, loads Scikit-learn's built-in `load_diabetes` dataset (442 rows), prints shape/head/describe/nulls/duplicates, and checks the correlation between `bmi` and `target` (`0.5865`).
- **Steps 6–7:** Selects `X = df[["bmi"]]` (2D DataFrame) and `y = df["target"]` (1D Series), then performs an 80/20 `train_test_split(random_state=42)`.
- **Steps 8–9:** Wraps `StandardScaler()` and `LinearRegression()` inside a `Pipeline` and fits ONLY on `X_train, y_train` (preventing data leakage).
- **Steps 10–13:** Predicts on `X_test`, computes MAE/MSE/RMSE/$R^2$, prints the learned slope and intercept, and plots the regression line alongside a residual scatter plot.

## 11. Output & What the Model Learned (Verified Run)
When executed with `C:\Users\dushy\anaconda3\python.exe`:
- **BMI–Target Correlation:** `0.5865`
- **Learned Slope ($m$ on scaled BMI):** `47.14` (each +1 standard deviation increase in BMI raises predicted disease progression by ~47.14 units)
- **Intercept ($c$):** `153.74` (predicted progression for an average-BMI patient)
- **Test MAE:** `52.26` | **Test MSE:** `4061.83` | **Test RMSE:** `63.73` | **Test $R^2$:** `0.2334`

**Why is $R^2$ only `0.2334`?** Because BMI alone explains ~23.3% of the variation in diabetes progression! Using all 10 patient features in **Multiple Linear Regression** nearly doubles $R^2$ to `0.4526`.

## 12. Overfitting, Underfitting & Bias-Variance
Simple Linear Regression has **high bias and low variance** — it rarely overfits (only 2 parameters: $m$ and $c$), so its main risk is **underfitting** when the real world is curved or depends on more than one variable.

## 13. Model Evaluation & Interpretation
- **MAE (`52.26`):** Average absolute error in the exact units of the target. Easy to explain to non-technical stakeholders.
- **RMSE (`63.73`):** Penalizes large errors more than MAE. Since `63.73 > 52.26`, a few patients have noticeably larger prediction errors.
- **$R^2$ (`0.2334`):** Fraction of variance explained compared to simply guessing the mean every time ($R^2 = 0$).

## 14. Interview Questions & Answers

**Q1 (Beginner): Why do we square residuals in OLS instead of just adding them up?**  
Because positive and negative errors would cancel each other out! Squaring makes all errors positive, penalizes big mistakes heavily, and gives a smooth differentiable curve with a single global minimum.

**Q2 (Beginner): Why should `X` be 2D (`df[["bmi"]]`) while `y` is 1D (`df["target"]`) in Scikit-learn?**  
Scikit-learn expects feature matrices with shape `(n_samples, n_features)` even when `n_features == 1`.

**Q3 (Intermediate): Does `StandardScaler` change the $R^2$ or predictions of Simple Linear Regression?**  
No! Scaling rescales $m$ and shifts $c$, leaving predictions and $R^2$ identical — however, scaling becomes essential once you add regularization (Ridge/Lasso) or Gradient Descent.

## 15. Practice Exercises
1. In `simple_linear_regression.py`, replace `"bmi"` with `"s5"` (a blood serum measurement). Does Test $R^2$ increase or decrease?
2. Run `house_price_prediction.py` and add a single extreme outlier house `(House_Size=1700, House_Price=200)`. Observe how much the slope changes.

<details>
<summary>Show Exercise Solutions</summary>

1. Change `X = df[["bmi"]]` to `X = df[["s5"]]` and update the plot labels; compare the printed `R2 Score` against `0.2334`.
2. Notice the regression line tilts sharply upward toward the outlier — demonstrating OLS sensitivity to outliers.

</details>
