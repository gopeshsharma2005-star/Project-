# Multiple Linear Regression

> **Category:** Core Supervised Regression Algorithm  
> **Runnable Script:** [`multiple_linear_regression.py`](./multiple_linear_regression.py)  
> **Preserved Original Script:** [`profit_prediction.py`](./profit_prediction.py) *(requires `datasets/mlr.csv` — demonstrates `ColumnTransformer` + `OneHotEncoder`)*

---

## 1. What Is Multiple Linear Regression?
Multiple Linear Regression extends Simple Linear Regression by using **two or more input features** ($x_1, x_2, \dots, x_p$) together to predict a single continuous number ($y$).

## 2. Why Was It Developed?
Real-world outcomes almost never depend on just one variable. A house's price depends on size, location, age, and nearby transit; diabetes progression depends on BMI, blood pressure, age, and blood serum tests simultaneously.

## 3. How Does It Work Internally (Step by Step)?
1. Assign a weight (coefficient $\beta_j$) to every feature plus one overall intercept $\beta_0$.
2. Predict $\hat{y}_i = \beta_0 + \beta_1 x_{i1} + \beta_2 x_{i2} + \dots + \beta_p x_{ip}$.
3. Solve for the vector of coefficients $\boldsymbol{\beta}$ that minimizes the sum of squared residuals across all training samples (via SVD / Normal Equation in Scikit-learn).

## 4. Mathematical Intuition & Essential Formula
$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p$$

In matrix form (Normal Equation):

$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^T \mathbf{X})^{-1}\mathbf{X}^T \mathbf{y}$$

**Adjusted $R^2$** (essential when using multiple features):

$$R^2_{\text{adj}} = 1 - (1 - R^2)\frac{n - 1}{n - p - 1}$$

where $n$ is the sample count and $p$ is the number of features.

## 5. Important Parameters
- `fit_intercept=True`: Learns $\beta_0$.
- Preprocessing parameters (`OneHotEncoder(drop="first")`): Dropping one dummy column per categorical variable prevents the **dummy variable trap** (perfect multicollinearity).

## 6. When to Use It & When NOT to Use It
- **Use it when:** Multiple numeric/categorical features have roughly additive, linear effects on a continuous target and you want clear feature weights.
- **Do NOT use it when:** Features are strongly correlated (multicollinearity makes coefficients unstable — use **Ridge** or **Lasso**), or complex feature interactions/non-linearities dominate (use **Random Forest**, **Gradient Boosting**, or **SVR**).

## 7. Assumptions & Limitations
1. Linearity between each feature and target.
2. **No severe multicollinearity** (features shouldn't be near-duplicates of one another).
3. Homoscedasticity and independent residuals.
4. **Limitation:** Adding random useless features always makes ordinary $R^2$ stay the same or increase on training data — that is why we check **Adjusted $R^2$** and test-set performance.

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Estimating startup profit from R&D Spend, Administration Spend, Marketing Spend, and State (`profit_prediction.py`), or forecasting patient disease progression from 10 clinical measurements (`multiple_linear_regression.py`).
- **Analogy:** Scoring a cricket all-rounder by combining batting average, bowling economy, and fielding catches, where each skill gets its own weight.

## 9. Small Numerical Example
Suppose $\text{Profit} = 50000 + 0.80(\text{R\&D}) + 0.03(\text{Marketing})$.  
For a startup spending \$100,000 on R&D and \$200,000 on Marketing:  
$$\widehat{\text{Profit}} = 50000 + 80000 + 6000 = \$136,000$$

## 10. Python Implementation Walkthrough (`multiple_linear_regression.py`)
- Loads all 10 features + target from `load_diabetes` (442 rows, 0 missing values).
- Computes EDA correlations (`bmi: 0.586`, `s5: 0.566`, `bp: 0.441`).
- Splits 80/20 (`353` train, `89` test).
- Builds a `Pipeline([("scaler", StandardScaler()), ("regressor", LinearRegression())])` so standardized coefficients can be compared fairly.
- Evaluates Train $R^2$, Test $R^2$, Test Adjusted $R^2$, MAE, MSE, and RMSE, and plots Actual vs. Predicted alongside a coefficient bar chart.

## 11. Output & What the Model Learned (Verified Run)
- **Train $R^2$:** `0.5279` | **Test $R^2$:** `0.4526` | **Test Adjusted $R^2$:** `0.3824`
- **Test MAE:** `42.79` | **Test MSE:** `2900.19` | **Test RMSE:** `53.85`
- **Notice something super interesting in the learned coefficients:** `s1` (`-44.45`) and `s2` (`+24.64`) have huge opposite signs even though `s1` has a *positive* raw correlation (`+0.212`) with the target! That is **multicollinearity in action** — and motivates why Ridge and Lasso Regression were invented.

## 12. Overfitting, Underfitting & Bias-Variance
Compared to Simple Linear Regression (`Test R2 = 0.2334`), adding all 10 features reduced underfitting sharply (`Test R2 = 0.4526`). However, the gap between Train $R^2$ (`0.5279`) and Test $R^2$ (`0.4526`) plus unstable `s1`/`s2` weights shows moderate variance that regularization can improve.

## 13. Model Evaluation & Interpretation
Always report **Adjusted $R^2$** alongside $R^2$ for multi-feature regression: here $R^2 = 0.4526$ drops to Adjusted $R^2 = 0.3824$ on the 89-row test set because 10 features consume degrees of freedom.

## 14. Interview Questions & Answers

**Q1 (Beginner): What is the difference between $R^2$ and Adjusted $R^2$?**  
Regular $R^2$ never decreases when you add more columns (even random noise!). Adjusted $R^2$ penalizes the number of features $p$ and drops if a new feature doesn't improve predictions enough to justify its complexity.

**Q2 (Intermediate): What is multicollinearity and why is it a problem?**  
Multicollinearity happens when two or more input features are strongly correlated with each other. Predictions may still look okay, but individual coefficients become huge, unstable, and can even flip signs (like `s1` above). Fix it with Ridge/Lasso or by dropping redundant features.

**Q3 (Intermediate): Why do we use `OneHotEncoder(drop="first")` inside `ColumnTransformer`?**  
It avoids creating redundant linearly dependent columns (dummy variable trap) and, when placed inside a `Pipeline`, guarantees the encoder only learns categories from `X_train`.

## 15. Practice Exercises
1. Drop `age` and `sex` (lowest raw correlations) in `multiple_linear_regression.py` and check whether Test Adjusted $R^2$ improves.
2. Check the correlation matrix between `s1` and `s2` (`df["s1"].corr(df["s2"])`) to verify why their coefficients opposed each other.

<details>
<summary>Show Exercise Solutions</summary>

1. Use `X = df.drop(columns=["target", "age", "sex"])` and compare `adjusted_r2` against `0.3824`.
2. `df["s1"].corr(df["s2"])` is approximately `0.897` — extremely strong collinearity between total cholesterol (`s1`) and LDL cholesterol (`s2`)!

</details>
