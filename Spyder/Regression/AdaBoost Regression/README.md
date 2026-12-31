# AdaBoost Regression

> **Category:** Ensemble Regression Algorithm (Adaptive Sample-Weight Boosting)  
> **Runnable Script:** [`adaboost_regression.py`](./adaboost_regression.py)

---

## 1. What Is AdaBoost Regression?
AdaBoost (**Adaptive Boosting**) trains a sequence of weak regressors (usually shallow Decision Trees) where **hard-to-predict rows receive higher sampling weights** so the next tree pays extra attention to them.

## 2. Why Was It Developed?
AdaBoost was one of the earliest and most influential boosting algorithms (Freund & Schapire, 1997; Drucker's AdaBoost.R2 for regression), proving theoretically that combining many weak learners can build a strong predictor.

## 3. How Does It Work Internally (Step by Step)?
1. Give every training row equal starting weight ($w_i = 1/n$).
2. Train a weak regressor (e.g., `DecisionTreeRegressor(max_depth=3)`) on a weighted bootstrap sample.
3. Compute each row's relative prediction error $L_i \in [0, 1]$ (`linear`, `square`, or `exponential` loss).
4. Compute the model's overall weighted loss $\bar{L}$ and model confidence weight $\beta$.
5. **Increase the weights** of rows with large errors and shrink weights of easy rows.
6. Repeat for `n_estimators` rounds. Final prediction = **weighted median** of all trees' predictions.

## 4. Mathematical Intuition & Essential Formula
Normalized sample error (linear loss):

$$L_i = \frac{|y_i - \hat{y}_i|}{\max_j |y_j - \hat{y}_j|}, \qquad \bar{L} = \sum_{i=1}^{n} w_i L_i, \qquad \beta = \frac{\bar{L}}{1 - \bar{L}}$$

Weight update: $w_i \leftarrow w_i \cdot \beta^{1 - L_i}$ (then normalized to sum to 1). Rows with small error ($L_i \approx 0$) shrink by $\beta$; hard rows ($L_i \approx 1$) keep higher weight!

## 5. Important Parameters (`AdaBoostRegressor`)
- `estimator`: Weak base learner (default `DecisionTreeRegressor(max_depth=3)`).
- `n_estimators` (default `50`): Maximum boosting rounds.
- `learning_rate` (default `1.0`): Controls how aggressively sample weights adjust each round.
- `loss`: `"linear"`, `"square"`, or `"exponential"` error scaling.

## 6. When to Use It & When NOT to Use It
- **Use it when:** You want a straightforward boosting upgrade over a single Decision Tree on clean tabular data.
- **Do NOT use it when:** Your dataset contains extreme **outliers** or label noise — AdaBoost keeps boosting the weight of outliers, which can degrade accuracy! (Use Huber Gradient Boosting or Random Forest instead.)

## 7. Assumptions & Limitations
- No feature scaling or linearity assumptions.
- **Outlier sensitivity:** Because large errors get repeatedly up-weighted, noisy outliers can hijack later trees.
- Usually outperformed by Gradient Boosting / XGBoost / LightGBM on complex datasets.

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Improving a shallow baseline rule-based estimator for medical or energy metrics.
- **Analogy:** Studying with **flashcards** — every question you get wrong goes back to the front of the deck more often so you practice the hardest concepts until you master them.

## 9. Small Numerical Example
Suppose 3 trees predict `[140, 155, 162]` with model confidence weights `[0.2, 0.5, 0.3]`. Because `155` reaches the cumulative 50% weight threshold, the weighted median prediction is **155** (making AdaBoost's aggregation more robust than an unweighted mean).

## 10. Python Implementation Walkthrough (`adaboost_regression.py`)
- Loads `load_diabetes` (442 rows, 10 features) and splits 80/20.
- Trains a single `DecisionTreeRegressor(max_depth=3)` baseline first so you can directly see the boosting gain!
- Trains `AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3), n_estimators=100, learning_rate=0.5, loss="linear", random_state=42)`.
- Prints Single Tree vs. AdaBoost metrics and plots Actual vs. Predicted + Feature Importances.

## 11. Output & What the Model Learned (Verified Run)
- **Single Weak Tree (`max_depth=3`) Test $R^2$:** `0.3294`
- **AdaBoost Regressor Train $R^2$:** `0.6386` | **Test $R^2$:** **`0.4517`** | **Adjusted $R^2$:** `0.3814`
- **Test MAE:** `44.07` | **Test MSE:** `2905.01` | **Test RMSE:** `53.90`
- **Clear boosting proof:** Boosting jumped Test $R^2$ from `0.3294` all the way to **`0.4517`** (+0.1223 gain over the exact same single tree!).

## 12. Overfitting, Underfitting & Bias-Variance
AdaBoost reduces bias strongly compared to a single weak tree, while using `learning_rate=0.5` and `max_depth=3` keeps variance controlled (`Train R2 = 0.6386` vs `Test R2 = 0.4517`).

## 13. Model Evaluation & Interpretation
Compare AdaBoost directly against its base `estimator` on the same test set to verify boosting actually helped, and check residuals for outlier pull.

## 14. Interview Questions & Answers

**Q1 (Beginner): How does AdaBoost differ from Gradient Boosting?**  
AdaBoost tweaks **row weights** so later trees focus on high-error examples. Gradient Boosting fits each new tree directly to the **residual errors** (negative gradients) of the loss function.

**Q2 (Intermediate): Why is AdaBoost sensitive to noisy outliers?**  
Outliers consistently have huge errors, so AdaBoost keeps increasing their sampling weights round after round, forcing trees to chase noise instead of general patterns.

## 15. Practice Exercises
1. Try `loss="square"` and `loss="exponential"` in `adaboost_regression.py` and compare Test RMSE.
2. Compare `learning_rate=0.1` vs `learning_rate=1.0` with `n_estimators=100`.

<details>
<summary>Show Exercise Solutions</summary>

1. `"square"` and `"exponential"` penalize large errors even more sharply than `"linear"`, which can help on clean data or hurt if outliers exist.
2. Smaller `learning_rate` (like `0.1–0.5`) typically gives steadier test performance than `1.0`.

</details>
