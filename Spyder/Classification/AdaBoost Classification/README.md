# AdaBoost Classification

> **Category:** Ensemble Classification Algorithm (Adaptive Weight Boosting)  
> **Runnable Script:** [`adaboost_classification.py`](./adaboost_classification.py)  
> **Also See:** [`Spyder/Boosting/ensemble_learning.py`](../../Boosting/ensemble_learning.py) (preserved Bagging vs. AdaBoost vs. Stacking comparison)

---

## 1. What Is AdaBoost Classification?
AdaBoost (**Adaptive Boosting**) combines many tiny one-split trees (**Decision Stumps**, `max_depth=1`) sequentially, increasing the importance weight of **misclassified examples** after each round so the next stump concentrates on the hardest cases.

## 2. Why Was It Developed?
A single Decision Stump can only ask *one* question — weak on its own (`92.11%` accuracy here). AdaBoost proved that sequencing weak learners with adaptive sample weights creates a strong, accurate classifier (`95.61%`!).

## 3. How Does It Work Internally (Step by Step)?
1. Assign equal weight $w_i = 1/n$ to every training row.
2. Train a Decision Stump (`max_depth=1`) on the weighted data.
3. Compute its weighted error rate $\epsilon_t$.
4. Give accurate stumps a bigger **voting voice** $\alpha_t$, and **increase the weights** of rows that the stump got wrong.
5. Repeat for `n_estimators` rounds; final class comes from the weighted vote of all stumps!

## 4. Mathematical Intuition & Essential Formula
Stump voting weight (classic binary AdaBoost):

$$\alpha_t = \frac{1}{2}\ln\left(\frac{1 - \epsilon_t}{\epsilon_t}\right)$$

- Error $\epsilon_t \to 0 \implies$ huge positive vote $\alpha_t$.
- Random guess $\epsilon_t = 0.5 \implies \alpha_t = 0$ (no voice).

## 5. Important Parameters (`AdaBoostClassifier`)
- `estimator`: Weak learner (default `DecisionTreeClassifier(max_depth=1)`).
- `n_estimators` (default `50`): Number of boosting rounds.
- `learning_rate` (default `1.0`): Shrinks each stump's voting weight (`0.5` often generalizes better).

## 6. When to Use It & When NOT to Use It
- **Use it when:** Clean binary tabular data where you want a lightweight, easy-to-understand boosting ensemble.
- **Do NOT use it when:** Your dataset has mislabeled rows or extreme outliers — AdaBoost repeatedly boosts the weight of bad labels!

## 7. Assumptions & Limitations
- No feature scaling needed.
- Sensitive to noisy/mislabeled training examples.
- Raw probabilities are less sharply calibrated (`Log Loss = 0.3829`) than Gradient Boosting (`0.1077`) or Logistic Regression (`0.0777`).

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Classic Viola-Jones face detection in cameras, binary medical screening.
- **Analogy:** Preparing for a multiple-choice exam by re-drilling ONLY the questions you missed on previous mock tests until you nail every hard topic.

## 9. Small Numerical Example
If Stump #1 gets 90% accuracy ($\epsilon_1 = 0.10$), its voting weight is $\alpha_1 = 0.5 \ln(0.9/0.1) = 1.10$. The 10% of rows it missed get their weights multiplied up so Stump #2 prioritizes separating them!

## 10. Python Implementation Walkthrough (`adaboost_classification.py`)
- Loads `load_breast_cancer` (569 rows, 30 features) with a stratified 80/20 split.
- Trains a single `DecisionTreeClassifier(max_depth=1)` baseline first (`0.9211` accuracy).
- Trains `AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=100, learning_rate=0.5, random_state=42)`.
- Prints Single Stump vs. AdaBoost metrics, Top 8 Feature Importances, and plots Confusion Matrix + Importances.

## 11. Output & What the Model Learned (Verified Run)
- **Single Decision Stump (`max_depth=1`) Accuracy:** `0.9211`
- **AdaBoost Classifier Test Accuracy:** **`0.9561`** (+3.50% jump over a single stump!)
- **Precision:** `0.9467` | **Recall:** `0.9861` | **F1-Score:** `0.9660`
- **ROC-AUC:** `0.9835` | **PR-AUC:** `0.9897` | **Log Loss:** `0.3829`
- **Top Features:** `worst concave points` (`0.1537`), `worst texture` (`0.1039`), `worst radius` (`0.0761`).

## 12. Overfitting, Underfitting & Bias-Variance
Because each base learner is a simple depth-1 stump, AdaBoost reduces **bias** steadily across rounds while remaining surprisingly resistant to overfitting on clean data — unless noisy outliers are present.

## 13. Model Evaluation & Interpretation
Compare AdaBoost directly against its base stump (`0.9211 → 0.9561`) and inspect both Recall (`0.9861`) and Log Loss (`0.3829`).

## 14. Interview Questions & Answers

**Q1 (Beginner): What is a "Decision Stump"?**  
A Decision Tree with `max_depth=1` — just one root split and two leaves. It is the classic weak learner used in AdaBoost.

**Q2 (Intermediate): Why can label noise hurt AdaBoost more than Random Forest?**  
Random Forest treats every row equally via random bootstrap samples, so a few mislabeled rows average out. AdaBoost keeps up-weighting misclassified rows, causing later stumps to obsess over mislabeled noise.

## 15. Practice Exercises
1. Change `max_depth=1` to `max_depth=2` in `adaboost_classification.py` and compare Test Accuracy and ROC-AUC.
2. Compare `n_estimators=20` vs `n_estimators=200`.

<details>
<summary>Show Exercise Solutions</summary>

1. Depth-2 base trees can capture simple pairwise feature interactions, sometimes improving accuracy slightly on complex tabular problems.
2. Too few stumps (`20`) underfits slightly, while `100–200` with `learning_rate=0.5` reaches stable test performance.

</details>
