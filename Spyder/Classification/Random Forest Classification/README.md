# Random Forest Classification

> **Category:** Ensemble Classification Algorithm (Bagging + Random Feature Subspaces)  
> **Runnable Script:** [`random_forest_classification.py`](./random_forest_classification.py)

---

## 1. What Is Random Forest Classification?
Random Forest Classification trains **hundreds of diverse Decision Trees** on random bootstrap samples and random feature subsets, then averages their class probabilities (soft voting) for a vastly more accurate and stable prediction.

## 2. Why Was It Developed?
A single Decision Tree overfits easily (`Test Acc = 0.9123` unpruned, `Log Loss = 1.0624`). Random Forest keeps all the non-linear power of trees while dramatically reducing **variance** and overconfident errors.

## 3. How Does It Work Internally (Step by Step)?
1. Create $B$ bootstrap training sets (`n_estimators=200`).
2. Grow each tree while checking only $\sqrt{p}$ random features (`max_features="sqrt"`) at every split.
3. For a test sample, pass it through all 200 trees and **average their predicted class probabilities** (soft voting).
4. Evaluate unused rows per tree for a free **Out-of-Bag (OOB)** accuracy estimate.

## 4. Mathematical Intuition & Essential Formula
Soft-voting probability estimate across $B$ trees:

$$\hat{P}(y = 1 \mid \mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} \hat{p}_b(y = 1 \mid \mathbf{x})$$

## 5. Important Parameters (`RandomForestClassifier`)
- `n_estimators` (`100–300`): More trees smooth probabilities and lower variance.
- `max_depth` / `min_samples_leaf`: Prevents individual trees from memorizing noise.
- `max_features` (default `"sqrt"` for classification): Decorrelates trees.
- `class_weight="balanced"` / `"balanced_subsample"`: Handles imbalanced datasets cleanly.
- `oob_score=True`: Free built-in validation score.

## 6. When to Use It & When NOT to Use It
- **Use it when:** You want a rock-solid, low-maintenance tabular classifier that handles non-linearities, feature interactions, and mixed scales out of the box.
- **Do NOT use it when:** You need a tiny ultra-fast linear model, simple equation-based explainability, or sparse high-dimensional text (Logistic Regression / Linear SVM / Naive Bayes shine there).

## 7. Assumptions & Limitations
- No scaling or distribution assumptions.
- Harder to inspect than a single tree (use feature importances or permutation importance).
- Larger memory footprint when `n_estimators` and depth are huge.

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Fraud detection, customer churn prediction, tumor classification, loan default scoring.
- **Analogy:** Getting a medical diagnosis from a **panel of 200 independent specialists** instead of relying on a single doctor's opinion.

## 9. Small Numerical Example
If 165 out of 200 trees predict Benign and 35 predict Malignant, Random Forest outputs $\hat{P}(\text{Benign}) = 165/200 = 0.825$ → **Benign**!

## 10. Python Implementation Walkthrough (`random_forest_classification.py`)
- Loads `load_breast_cancer` (569 rows, 30 features) with a stratified 80/20 split.
- Trains `RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=2, oob_score=True, random_state=42)`.
- Prints Train Accuracy, OOB Accuracy, Test Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Log Loss, and Top 10 Feature Importances, and plots Confusion Matrix + ROC/PR curves + Top Features.

## 11. Output & What the Model Learned (Verified Run)
- **Train Acc:** `0.9934` | **Out-of-Bag (OOB) Acc:** `0.9560` | **Test Acc:** `0.9561`
- **Precision:** `0.9589` | **Recall:** `0.9722` | **F1-Score:** `0.9655`
- **ROC-AUC:** `0.9944` | **PR-AUC:** `0.9968` | **Log Loss:** **`0.1112`** *(nearly 10× better than single Decision Tree's `1.0624`!)*
- **Look at that OOB accuracy (`0.9560`) vs. unseen Test accuracy (`0.9561`)** — virtually identical!

## 12. Overfitting, Underfitting & Bias-Variance
Ensembling 200 trees slashed variance sharply compared to a single Decision Tree (`ROC-AUC: 0.9439 → 0.9944`, `Log Loss: 1.0624 → 0.1112`).

## 13. Model Evaluation & Interpretation
Checking **Log Loss** (`0.1112`) and **ROC-AUC** (`0.9944`) reveals just how much smoother Random Forest's probability estimates are compared to a single tree!

## 14. Interview Questions & Answers

**Q1 (Beginner): Does Scikit-learn's `RandomForestClassifier` use hard majority voting or soft probability averaging?**  
Scikit-learn averages the predicted **probabilities** across all trees (soft voting), which gives smoother ROC-AUC and lower Log Loss than hard 0/1 voting.

**Q2 (Intermediate): Why is Gini `feature_importances_` sometimes biased, and what is a better alternative?**  
Impurity-based feature importance favors high-cardinality numeric features and splits importance across correlated predictors. `sklearn.inspection.permutation_importance` on the validation/test set gives a more reliable measure of actual predictive impact.

## 15. Practice Exercises
1. Compute `permutation_importance` on `(X_test, y_test)` and compare it to `rf_model.feature_importances_`.
2. Add `class_weight="balanced"` and check whether Malignant Recall increases from `0.93`.

<details>
<summary>Show Exercise Solutions</summary>

1. `from sklearn.inspection import permutation_importance` measures how much test F1/accuracy drops when each column is randomly shuffled.
2. `class_weight="balanced"` penalizes misclassifying the smaller Malignant class (37%) more heavily, often nudging Malignant Recall upward.

</details>
