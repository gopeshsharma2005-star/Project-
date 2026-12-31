# K-Nearest Neighbors (KNN) Regression

> **Category:** Non-Parametric, Instance-Based Regression Algorithm  
> **Runnable Script:** [`knn_regression.py`](./knn_regression.py)  
> **Preserved Original Scripts:** [`knn_regression_house_price.py`](./knn_regression_house_price.py) (runnable), [`knn_regression_petrol_price.py`](./knn_regression_petrol_price.py) *(requires `datasets/Petrol_Price_1_Year_Dataset.csv`)*, [`knn_regression_salary.py`](./knn_regression_salary.py) *(requires `datasets/SE.csv`)*

---

## 1. What Is KNN Regression?
KNN Regression predicts a value for a new data point by finding the **$K$ most similar training examples** (nearest neighbors) and taking the average (or distance-weighted average) of their target values.

## 2. Why Was It Developed?
Sometimes data has local patterns that don't follow any global straight line or formula. KNN makes **zero assumptions** about the shape of the function — it simply trusts that *similar inputs should have similar outputs*.

## 3. How Does It Work Internally (Step by Step)?
1. **Training phase ("lazy learning"):** Scale the features (`StandardScaler`) and store the training dataset in memory — no equation is fitted!
2. **Prediction phase:** For a new point $x_{\text{new}}$:
   - Compute the distance (usually Euclidean) from $x_{\text{new}}$ to every training row.
   - Pick the $K$ closest rows.
   - Return their mean target (`weights="uniform"`) or inverse-distance weighted average (`weights="distance"`).

## 4. Mathematical Intuition & Essential Formula
Euclidean distance between two points $\mathbf{a}$ and $\mathbf{b}$:

$$d(\mathbf{a}, \mathbf{b}) = \sqrt{\sum_{j=1}^{p}(a_j - b_j)^2}$$

Uniform KNN prediction:

$$\hat{y} = \frac{1}{K}\sum_{i \in N_K(x)} y_i$$

Distance-weighted KNN prediction (closer neighbors count more):

$$\hat{y} = \frac{\sum_{i \in N_K(x)} \frac{1}{d_i} y_i}{\sum_{i \in N_K(x)} \frac{1}{d_i}}$$

## 5. Important Parameters (`KNeighborsRegressor`)
- `n_neighbors` ($K$, default `5`): How many neighbors vote. Small $K$ = noisy/overfit; large $K$ = overly smooth/underfit.
- `weights`: `"uniform"` (equal vote) vs. `"distance"` (closer neighbors carry stronger weight).
- `metric` / `p`: `p=2` is Euclidean distance; `p=1` is Manhattan distance.

## 6. When to Use It & When NOT to Use It
- **Use it when:** Dataset is small-to-medium, has low-to-moderate feature count, and local similarity makes intuitive sense.
- **Do NOT use it when:** Dataset has millions of rows (slow predictions!), has 100+ features (**Curse of Dimensionality** makes all distances look similar), or features aren't scaled.

## 7. Assumptions & Limitations
- **Mandatory feature scaling (`StandardScaler`):** Without scaling, a feature ranging `0–100,000` completely drowns out a feature ranging `0–10`.
- Sensitive to irrelevant/noisy features and outliers (especially when $K$ is small).
- Slow at prediction time because it searches training points.

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Estimating a home's price by averaging the sale prices of the 5 most comparable homes sold nearby ("comps" in real estate).
- **Analogy:** Guessing a new student's exam score by averaging the scores of the $K$ classmates with the most similar study hours and attendance.

## 9. Small Numerical Example
Suppose 3 nearest houses to a 1450 sq ft home are:
- 1400 sq ft (distance 50) → 56 Lakhs
- 1500 sq ft (distance 50) → 60 Lakhs
- 1300 sq ft (distance 150) → 52 Lakhs

Uniform average = $(56 + 60 + 52) / 3 = 56.0$ Lakhs.  
Distance-weighted average gives 1400 & 1500 sq ft 3× more weight than 1300 sq ft → **57.14 Lakhs** (much closer to the true 58 Lakhs!).

## 10. Python Implementation Walkthrough (`knn_regression.py`)
- Loads `load_diabetes` (442 rows, 10 features) and splits 80/20.
- Tests `K = [1, 3, 5, 7, 11, 15, 21, 31]` inside `Pipeline([StandardScaler, KNeighborsRegressor(weights="distance")])`.
- Picks the top `K` (`7`), prints full evaluation metrics (MAE, MSE, RMSE, $R^2$, Adjusted $R^2$), and plots the K-vs-RMSE curve alongside Actual vs. Predicted.

## 11. Output & What the Model Learned (Verified Run)

| $K$ | Test RMSE | Test $R^2$ | Behavior |
| :---: | :---: | :---: | :--- |
| **1** | `70.28` | `0.0678` | **Severe overfitting** (copying 1 noisy neighbor!) |
| **3** | `56.62` | `0.3950` | Much smoother |
| **5** | `54.76` | `0.4340` | Good balance |
| **7** | **`54.24`** | **`0.4446`** | **Best tested $K$** |
| **31** | `54.88` | `0.4315` | Beginning to oversmooth |

- **Final Model (`K=7, weights='distance'`):** MAE = `42.38`, MSE = `2942.48`, RMSE = `54.24`, $R^2$ = `0.4446`, Adjusted $R^2$ = `0.3734`.

## 12. Overfitting, Underfitting & Bias-Variance
- **$K = 1$:** Train $R^2 = 1.00$ (memorizes every point!) but Test $R^2 = 0.0678$ → extreme **variance (overfitting)**.
- **Very large $K \to n$:** Predicts the global average everywhere → extreme **bias (underfitting)**.

## 13. Model Evaluation & Interpretation
Notice that KNN (`MAE = 42.38`) actually achieved a slightly lower MAE than Multiple Linear Regression (`42.79`) and Random Forest (`43.73`) on this split once `K` was properly tuned and features were scaled!

## 14. Interview Questions & Answers

**Q1 (Beginner): Why is KNN called a "lazy learner"?**  
Because it does almost no mathematical optimization during `fit()` — it simply stores the scaled training points and delays all distance computation until `predict()` is called.

**Q2 (Intermediate): What is the Curse of Dimensionality in KNN?**  
As the number of features grows large, data points become sparse and the distance to the nearest neighbor becomes almost the same as the distance to the farthest point, making "nearest neighbors" meaningless.

## 15. Practice Exercises
1. Change `weights="distance"` to `weights="uniform"` in `knn_regression.py` and compare Test RMSE at `K=7`.
2. Remove `StandardScaler()` from the pipeline in `knn_regression_house_price.py` — does scaling matter when there is only 1 feature vs. 10 features?

<details>
<summary>Show Exercise Solutions</summary>

1. `weights="distance"` usually edges out `"uniform"` when closer points are genuinely more informative, especially for larger `K`.
2. With only 1 feature, all distances scale proportionally so nearest neighbors don't change; with 2+ features of different units, omitting `StandardScaler` distorts distances completely!

</details>
