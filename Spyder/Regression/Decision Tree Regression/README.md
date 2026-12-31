# Decision Tree Regression

> **Category:** Core Non-Linear Tree-Based Regression Algorithm  
> **Runnable Script:** [`decision_tree_regression.py`](./decision_tree_regression.py)  
> **Preserved Original Scripts:** [`house_decision.py`](./house_decision.py) (runnable), [`petrol_decision.py`](./petrol_decision.py) *(requires `datasets/Petrol_Price_1_Year_Dataset.csv`)*  
> *(Note: Your original `Loan Decision` script used `DecisionTreeClassifier`, so it was moved to [`Spyder/Classification/Decision Tree Classification/loan_decision_classifier.py`](../../Classification/Decision%20Tree%20Classification/loan_decision_classifier.py).)*

---

## 1. What Is Decision Tree Regression?
Decision Tree Regression predicts a number by asking a flowchart of simple **yes/no questions** (like *"Is BMI ≤ 0.005?"*) to group similar rows into leaf buckets, then predicting the **average target value** inside each leaf.

## 2. Why Was It Developed?
Linear models fail when relationships have sharp thresholds, curves, or interactions (e.g., *"high BMI matters even more when blood sugar `s5` is also high"*). Trees naturally model non-linear rules and interactions without needing manual polynomial features or feature scaling.

## 3. How Does It Work Internally (Step by Step)?
1. Start at the root node with all training rows.
2. Try every feature and possible split threshold (e.g., `bmi <= 0.005`).
3. Measure how much each split reduces **variance (MSE)** inside the left and right child nodes.
4. Pick the single split that achieves the biggest MSE reduction.
5. Repeat recursively on each child node until a stopping rule (`max_depth`, `min_samples_leaf`) is reached.
6. Each leaf stores the mean `y` of the training rows that landed there.

## 4. Mathematical Intuition & Essential Formula
At any split dividing node $S$ into $S_{\text{left}}$ and $S_{\text{right}}$, CART minimizes weighted MSE:

$$\text{Split Cost} = \frac{|S_{\text{left}}|}{|S|}\text{MSE}(S_{\text{left}}) + \frac{|S_{\text{right}}|}{|S|}\text{MSE}(S_{\text{right}})$$

Each leaf predicts:

$$\hat{y}_{\text{leaf}} = \frac{1}{|S_{\text{leaf}}|}\sum_{i \in S_{\text{leaf}}} y_i$$

## 5. Important Parameters (`DecisionTreeRegressor`)
- `max_depth`: Maximum levels of questions. The #1 defense against overfitting!
- `min_samples_split`: Minimum rows required to split a node further.
- `min_samples_leaf`: Minimum rows allowed in any final leaf (smooths noisy predictions).
- `criterion` (default `"squared_error"`): Can also be `"absolute_error"` (MAE) if outliers are heavy.

## 6. When to Use It & When NOT to Use It
- **Use it when:** You need a visual, human-readable set of rules for non-linear tabular data, or as the building block for Random Forests and Gradient Boosting.
- **Do NOT use it when:** You need smooth continuous curves, high accuracy on noisy data (use **Random Forest** or **Gradient Boosting** instead), or extrapolation beyond the training data range.

## 7. Assumptions & Limitations
- **No scaling or linearity assumptions** — big advantage!
- **High variance (instability):** Changing a few training rows can create a totally different tree.
- **Cannot extrapolate:** Predicts flat "staircase" constants; a house twice as large as anything in training gets the exact same price as the largest leaf!

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** A doctor triaging patient risk scores using clear cutoffs (*BMI > threshold → check serum level → estimate progression*).
- **Analogy:** Playing **"20 Questions"** to guess someone's monthly salary — each question narrows the group until you guess the group's average.

## 9. Small Numerical Example
Suppose 4 houses have sizes `[800, 900, 1500, 1600]` and prices `[32, 36, 60, 64]`.  
Splitting at `Size <= 1200` creates:
- Left leaf `[32, 36]` → predicts mean = **34** (MSE drops from 212 to 4!)
- Right leaf `[60, 64]` → predicts mean = **62** (MSE = 4).

## 10. Python Implementation Walkthrough (`decision_tree_regression.py`)
- Loads `load_diabetes` (442 rows, 10 features) and splits 80/20.
- Sweeps `max_depth = [2, 3, 4, 6, None]` to demonstrate overfitting numerically!
- Fits a clean pruned tree (`max_depth=3, min_samples_leaf=10`), evaluates MAE/MSE/RMSE/$R^2$, prints feature importances, and draws the actual tree diagram using `plot_tree`.

## 11. Output & What the Model Learned (Verified Run)

| `max_depth` | Train $R^2$ | Test $R^2$ | Test RMSE | Diagnosis |
| :---: | :---: | :---: | :---: | :--- |
| `2` | `0.4473` | `0.2949` | `61.12` | Underfitting (too shallow) |
| `3` | `0.5164` | `0.4159` | `55.63` | Good balance |
| `4` | `0.5750` | `0.4342` | `54.75` | Best depth tested |
| `6` | `0.7105` | `0.3654` | `57.99` | Overfitting begins |
| `None` | `0.7948` | `0.3545` | `58.48` | **Clear overfitting!** |

- **Final Pruned Tree (`max_depth=3, min_samples_leaf=10`):** Test $R^2$ = `0.4136`, MAE = `45.02`, RMSE = `55.74`.
- **Top Features:** `bmi` (`0.7387`) and `s5` (`0.1800`) drive over 91% of the splits!

## 12. Overfitting, Underfitting & Bias-Variance
Look at `max_depth=None` above: Train $R^2$ climbs to `0.7948` while Test $R^2$ crashes to `0.3545`! Unpruned trees have **low bias and very high variance**. Pruning (`max_depth`, `min_samples_leaf`) or ensembling (**Random Forest**) fixes this.

## 13. Model Evaluation & Interpretation
Inspect **both** `Train R2` vs `Test R2` (to spot memorization) AND `feature_importances_` (to verify the tree isn't splitting on noisy columns).

## 14. Interview Questions & Answers

**Q1 (Beginner): Do Decision Trees require `StandardScaler`?**  
No! Trees only check order comparisons (`feature <= threshold`), which never change when you multiply or shift a feature.

**Q2 (Intermediate): Why can't a Decision Tree extrapolate beyond its training target range?**  
Because every leaf outputs the average of training targets that fell into that leaf, so predictions can never exceed `max(y_train)` or fall below `min(y_train)`.

## 15. Practice Exercises
1. Change `max_depth=3` to `max_depth=4` in `decision_tree_regression.py` and compare Train vs. Test RMSE.
2. Switch `criterion="absolute_error"` and compare MAE vs. RMSE.

<details>
<summary>Show Exercise Solutions</summary>

1. At `max_depth=4` (with `min_samples_leaf=5`), Test $R^2$ reaches `0.4342` (`RMSE = 54.75`), before dropping at `max_depth=6`.
2. `criterion="absolute_error"` uses leaf medians instead of means, optimizing directly for MAE rather than MSE.

</details>
