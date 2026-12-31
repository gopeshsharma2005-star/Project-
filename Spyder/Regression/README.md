# Regression Curriculum & Benchmark Guide

Regression predicts a **continuous numerical value** (such as disease progression, house price, salary, or startup profit).

All 12 core algorithms below have been executed and verified with `C:\Users\dushy\anaconda3\python.exe` on the exact same **80/20 split (`random_state=42`)** of Scikit-learn's built-in Diabetes dataset (`442 samples × 10 features`), except Polynomial Regression (which uses a clean cubic curve to teach underfitting vs. overfitting).

---

## Verified Algorithm Comparison (Diabetes Dataset — 89 Test Samples)

| # | Algorithm | Type | Runnable Script | Guide | Test MAE | Test RMSE | Test $R^2$ | Adjusted $R^2$ | Status |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Simple Linear Regression** | Core (1 feature: `bmi`) | [`simple_linear_regression.py`](./Simple%20Linear%20Regression/simple_linear_regression.py) | [Guide](./Simple%20Linear%20Regression/README.md) | 52.26 | 63.73 | 0.2334 | — | Executed |
| 2 | **Multiple Linear Regression** | Core (10 features) | [`multiple_linear_regression.py`](./Multiple%20Linear%20Regression/multiple_linear_regression.py) | [Guide](./Multiple%20Linear%20Regression/README.md) | 42.79 | 53.85 | 0.4526 | 0.3824 | Executed |
| 3 | **Polynomial Regression** | Linear Basis Extension | [`polynomial_regression.py`](./Polynomial%20Regression/polynomial_regression.py) | [Guide](./Polynomial%20Regression/README.md) | 2.63* | 3.12* | 0.9474* | — | Executed |
| 4 | **Ridge Regression** | Regularized Variant (L2) | [`ridge_regression.py`](./Ridge%20Regression/ridge_regression.py) | [Guide](./Ridge%20Regression/README.md) | 43.03 | 53.44 | 0.4610 | 0.3919 | Executed |
| 5 | **Lasso Regression** | Regularized Variant (L1) | [`lasso_regression.py`](./Lasso%20Regression/lasso_regression.py) | [Guide](./Lasso%20Regression/README.md) | 42.84 | 52.90 | 0.4717 | 0.4040 | Executed |
| 6 | **Elastic Net Regression** | Regularized Variant (L1+L2) | [`elastic_net_regression.py`](./Elastic%20Net%20Regression/elastic_net_regression.py) | [Guide](./Elastic%20Net%20Regression/README.md) | 42.96 | 53.13 | 0.4673 | 0.3990 | Executed |
| 7 | **Decision Tree Regression** | Core Tree (`max_depth=3`) | [`decision_tree_regression.py`](./Decision%20Tree%20Regression/decision_tree_regression.py) | [Guide](./Decision%20Tree%20Regression/README.md) | 45.02 | 55.74 | 0.4136 | — | Executed |
| 8 | **Random Forest Regression** | Ensemble (Bagging) | [`random_forest_regression.py`](./Random%20Forest%20Regression/random_forest_regression.py) | [Guide](./Random%20Forest%20Regression/README.md) | 43.73 | 53.68 | 0.4562 | 0.3865 | Executed |
| 9 | **KNN Regression** | Instance-Based (`K=7`) | [`knn_regression.py`](./KNN%20Regression/knn_regression.py) | [Guide](./KNN%20Regression/README.md) | 42.38 | 54.24 | 0.4446 | 0.3734 | Executed |
| 10 | **Support Vector Regression (SVR)** | Kernel (`rbf, C=50`) | [`support_vector_regression.py`](./Support%20Vector%20Regression%20%28SVR%29/support_vector_regression.py) | [Guide](./Support%20Vector%20Regression%20%28SVR%29/README.md) | **39.14** | **50.12** | **0.5260** | **0.4652** | Executed |
| 11 | **Gradient Boosting Regression** | Ensemble (Boosting) | [`gradient_boosting_regression.py`](./Gradient%20Boosting%20Regression/gradient_boosting_regression.py) | [Guide](./Gradient%20Boosting%20Regression/README.md) | 42.42 | 52.31 | 0.4835 | 0.4172 | Executed |
| 12 | **AdaBoost Regression** | Ensemble (Boosting) | [`adaboost_regression.py`](./AdaBoost%20Regression/adaboost_regression.py) | [Guide](./AdaBoost%20Regression/README.md) | 44.07 | 53.90 | 0.4517 | 0.3814 | Executed |
| 13 | **XGBoost Regression** | Optional Extension | [`xgboost_regression.py`](./XGBoost%20Regression%20%28Optional%29/xgboost_regression.py) | [Guide](./XGBoost%20Regression%20%28Optional%29/README.md) | — | — | — | — | Optional (`xgboost` not installed) |
| 14 | **LightGBM Regression** | Optional Extension | [`lightgbm_regression.py`](./LightGBM%20Regression%20%28Optional%29/lightgbm_regression.py) | [Guide](./LightGBM%20Regression%20%28Optional%29/README.md) | — | — | — | — | Optional (`lightgbm` not installed) |

*\*Polynomial Regression metrics are measured on its dedicated synthetic curved teaching dataset (Degree 3).*  
*Also see [`Gradient Descent/`](./Gradient%20Descent/README.md) for preserved Mini-Batch GD (from scratch) and SGD learning scripts.*

---

## Understanding Regression Evaluation Metrics (Why Each One Matters)

| Metric | Formula | What It Measures & Why It Matters |
| :--- | :--- | :--- |
| **MAE** (Mean Absolute Error) | $\frac{1}{n}\sum \|y_i - \hat{y}_i\|$ | Average error size in the exact units of $y$. Easy to explain and treats all errors linearly (less sensitive to outliers). |
| **MSE** (Mean Squared Error) | $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$ | Heavily penalizes large mistakes because errors are squared; smooth and differentiable for training optimization. |
| **RMSE** (Root Mean Squared Error) | $\sqrt{\text{MSE}}$ | Brings MSE back into the original units of $y$ while still punishing large errors more strongly than MAE. |
| **$R^2$ (R-Squared)** | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | Proportion of variance explained compared to a dumb baseline that always predicts $\bar{y}$ (`1.0` = perfect, `0.0` = mean baseline). |
| **Adjusted $R^2$** | $1 - (1 - R^2)\frac{n-1}{n-p-1}$ | Penalizes adding useless features so you can fairly compare models with different numbers of predictors $p$. |
