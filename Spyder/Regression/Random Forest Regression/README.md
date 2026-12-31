# Random Forest Regression

> **Category:** Ensemble Regression Algorithm (Bagging of Decision Trees)  
> **Runnable Script:** [`random_forest_regression.py`](./random_forest_regression.py)

---

## 1. What Is Random Forest Regression?
Random Forest Regression builds **hundreds of slightly different Decision Trees** and averages their predictions together to produce a much smoother, more reliable estimate than any single tree.

## 2. Why Was It Developed?
A single Decision Tree overfits easily and changes dramatically if a few rows change (high variance). Random Forest fixes this by combining **Bootstrap Aggregating (Bagging)** with **random feature selection** at each split, making the trees diverse so their individual errors cancel out when averaged.

## 3. How Does It Work Internally (Step by Step)?
1. For each of the $B$ trees (`n_estimators`, e.g., 200):
   - Draw a **bootstrap sample** (random sample with replacement) of the training rows.
   - Grow a Decision Tree where, at every split, only a random subset of features (`max_features`) is considered.
2. To predict a new sample $x$, pass $x$ down all $B$ trees and take the **average** of their outputs.
3. Bonus: Every tree leaves out ~37% of training rows ("Out-of-Bag" / OOB rows), which gives a free built-in validation score (`oob_score=True`).

## 4. Mathematical Intuition & Essential Formula
$$\hat{y}_{\text{RF}}(x) = \frac{1}{B}\sum_{b=1}^{B} T_b(x)$$

Averaging $B$ trees with variance $\sigma^2$ and pairwise correlation $\rho$ reduces prediction variance to:

$$\text{Var}(\hat{y}_{\text{RF}}) = \rho \sigma^2 + \frac{1 - \rho}{B}\sigma^2$$

Lower correlation $\rho$ (from random feature sampling) makes the forest dramatically steadier!

## 5. Important Parameters (`RandomForestRegressor`)
- `n_estimators` (default `100`): Number of trees. More trees stabilize variance (with diminishing returns).
- `max_depth` / `min_samples_leaf`: Controls individual tree complexity and prevents overfitting noisy targets.
- `max_features` (default `1.0` for regression; `"sqrt"` often reduces tree correlation).
- `oob_score=True`: Enables free Out-of-Bag validation $R^2$.
- `n_jobs=-1`: Uses all CPU cores in parallel.

## 6. When to Use It & When NOT to Use It
- **Use it when:** You have medium-sized tabular data with non-linear relationships, mixed feature scales, and want a strong, low-tuning baseline.
- **Do NOT use it when:** You need ultra-fast millisecond latency or tiny model files, need extrapolation beyond the training target range, or need simple linear equations to explain every split.

## 7. Assumptions & Limitations
- No linearity or feature-scaling assumptions.
- **Cannot extrapolate** beyond `[min(y_train), max(y_train)]`.
- Less interpretable than a single Decision Tree (though `feature_importances_` helps).

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Estimating used car prices, house prices, or patient clinical progression across dozens of non-linear factors.
- **Analogy:** Asking **200 independent property valuers** (each looking at slightly different neighborhood clues) to estimate a home's price, then taking the average — much safer than trusting one valuer!

## 9. Small Numerical Example
If 5 trees predict `[145, 160, 152, 148, 155]` for a patient, the Random Forest outputs:
$$\hat{y} = \frac{145 + 160 + 152 + 148 + 155}{5} = 152.0$$

## 10. Python Implementation Walkthrough (`random_forest_regression.py`)
- Loads `load_diabetes` (442 rows, 10 features) and splits 80/20 (`random_state=42`).
- Trains `RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=4, oob_score=True, random_state=42)`.
- Prints Train $R^2$, Out-of-Bag $R^2$, Test $R^2$, Adjusted $R^2$, MAE, MSE, RMSE, and ranked feature importances.
- Plots Actual vs. Predicted and a Feature Importance bar chart.

## 11. Output & What the Model Learned (Verified Run)
- **Train $R^2$:** `0.7554` | **Out-of-Bag (OOB) $R^2$:** `0.4486` | **Test $R^2$:** `0.4562` | **Adjusted $R^2$:** `0.3865`
- **Test MAE:** `43.73` | **Test MSE:** `2881.15` | **Test RMSE:** `53.68`
- **Notice:** Random Forest (`Test R2 = 0.4562`) cleanly beat a single pruned Decision Tree (`0.4136`), and its free OOB score (`0.4486`) closely predicted the actual unseen Test $R^2$ (`0.4562`)!
- **Top Features:** `bmi` (`0.4157`), `s5` (`0.2684`), `bp` (`0.0807`).

## 12. Overfitting, Underfitting & Bias-Variance
Bagging slashes **variance** without drastically increasing bias. Note the remaining Train (`0.7554`) vs. Test (`0.4562`) gap — tuning `max_depth=4` or `min_samples_leaf=8` can tighten that gap further.

## 13. Model Evaluation & Interpretation
Always compare `Train R2`, `OOB R2`, and `Test R2` together. When `OOB R2` and `Test R2` agree closely, you have strong evidence your evaluation is trustworthy.

## 14. Interview Questions & Answers

**Q1 (Beginner): How is Random Forest different from plain Bagging of Decision Trees?**  
Plain Bagging only randomizes the *rows* (bootstrap sampling). Random Forest randomizes **both rows AND features** at every split so trees don't all look identical.

**Q2 (Intermediate): What is Out-of-Bag (OOB) score?**  
Each bootstrap sample uses ~63.2% of unique rows and leaves ~36.8% unused ("out of bag"). Predicting each row using only the trees that didn't see it during training gives a free cross-validation-like score.

## 15. Practice Exercises
1. Set `max_features="sqrt"` in `random_forest_regression.py` — does Test $R^2$ improve?
2. Try `n_estimators=10` vs. `n_estimators=300` and compare OOB $R^2$ and Test RMSE.

<details>
<summary>Show Exercise Solutions</summary>

1. Adding `max_features="sqrt"` further decorrelates trees, often reducing variance on datasets with correlated features like `s1`–`s6`.
2. With only `n_estimators=10`, predictions are noisier and OOB score fluctuates; by `200–300` trees, test RMSE stabilizes cleanly.

</details>
