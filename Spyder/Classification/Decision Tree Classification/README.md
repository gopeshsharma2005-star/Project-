# Decision Tree Classification

> **Category:** Core Rule-Based Tree Classifier  
> **Runnable Script:** [`decision_tree_classification.py`](./decision_tree_classification.py)  
> **Relocated Preserved Script:** [`loan_decision_classifier.py`](./loan_decision_classifier.py) *(moved from `Regression/Decision Tree Regression/Loan Decision` because it uses `DecisionTreeClassifier`)*

---

## 1. What Is Decision Tree Classification?
Decision Tree Classification predicts a category by sending each sample down a flowchart of **yes/no questions** (e.g., *"Is `worst radius <= 16.8`?"*) until it lands in a leaf node and receives that leaf's majority class.

## 2. Why Was It Developed?
Humans naturally make decisions with rules (doctors, loan officers, fraud analysts). Decision Trees learn those rules automatically from data, handle non-linear patterns effortlessly, and can be drawn as an intuitive diagram.

## 3. How Does It Work Internally (Step by Step)?
1. Start at the root node with all training samples.
2. For every feature and threshold, split the rows into Left and Right groups.
3. Measure how "pure" the child groups are using **Gini Impurity** (default) or **Entropy (Information Gain)**.
4. Pick the split that produces the **purest child nodes**.
5. Repeat recursively until stopping limits (`max_depth`, `min_samples_leaf`) are reached.

## 4. Mathematical Intuition & Essential Formula
**Gini Impurity** of a node with class proportions $p_c$:

$$\text{Gini} = 1 - \sum_{c} p_c^2$$

- Pure node (100% Benign, 0% Malignant): $\text{Gini} = 1 - (1^2 + 0^2) = 0$.
- Maximum impurity (50/50 split): $\text{Gini} = 1 - (0.5^2 + 0.5^2) = 0.5$.

**Entropy** (alternative criterion):

$$\text{Entropy} = -\sum_{c} p_c \log_2(p_c)$$

## 5. Important Parameters (`DecisionTreeClassifier`)
- `criterion`: `"gini"` (fast default) or `"entropy"` (information gain).
- `max_depth`: Controls tree depth — **critical to prevent overfitting!**
- `min_samples_leaf`: Minimum rows per leaf (smooths leaf probability estimates).
- `class_weight="balanced"`: Helps when minority classes are rare.

## 6. When to Use It & When NOT to Use It
- **Use it when:** Explainability to non-technical stakeholders is a top priority, or as a quick non-linear baseline without feature scaling.
- **Do NOT use it when:** You want peak accuracy and stability (single trees have high variance — use **Random Forest** or **Gradient Boosting**).

## 7. Assumptions & Limitations
- No scaling or linearity assumptions.
- **Unstable & prone to memorization:** Without `max_depth`, a tree grows until `Train Accuracy = 1.0000` by memorizing noise!
- Axis-aligned splits create blocky rectangular boundaries.

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Loan approval screening (`loan_decision_classifier.py`: Credit Score / Income / Age → Approve vs. Reject) or clinical biopsy triage (`decision_tree_classification.py`).
- **Analogy:** A hospital ER triage checklist (*Fever > 102°F? → Breathing trouble? → Admit immediately vs. Outpatient*).

## 9. Small Numerical Example
Suppose a node has 40 Benign and 10 Malignant tumors ($p_1 = 0.8, p_0 = 0.2$):
$$\text{Gini} = 1 - (0.8^2 + 0.2^2) = 1 - (0.64 + 0.04) = 0.32$$
If a split separates them cleanly into `[40 Benign, 0 Malignant]` (Gini = 0) and `[0 Benign, 10 Malignant]` (Gini = 0), Impurity drops by the full `0.32`!

## 10. Python Implementation Walkthrough (`decision_tree_classification.py`)
- Loads `load_breast_cancer` (569 rows, 30 features) with a stratified 80/20 split.
- Sweeps `max_depth = [2, 3, 4, 6, None]` to demonstrate overfitting clearly.
- Trains a pruned tree (`max_depth=3, min_samples_leaf=5`), evaluates all Phase 5 metrics, lists active features, and draws the full decision flowchart via `plot_tree()`.

## 11. Output & What the Model Learned (Verified Run)

| `max_depth` | Train Acc | Test Acc | Test F1 | Diagnosis |
| :---: | :---: | :---: | :---: | :--- |
| `2` | `0.9582` | `0.8947` | `0.9118` | Slightly underfit |
| **`3`** | **`0.9758`** | **`0.9386`** | **`0.9517`** | **Best balance** |
| `6` | `0.9978` | `0.9123` | `0.9286` | Overfitting |
| `None` | `1.0000` | `0.9123` | `0.9286` | **Textbook memorization!** |

- **Final Pruned Tree (`max_depth=3, min_samples_leaf=5`):** Accuracy `0.9386`, Precision `0.9452`, Recall `0.9583`, F1 `0.9517`, ROC-AUC `0.9439`, Log Loss `1.0624`.
- **Top Feature:** `worst radius` alone accounts for **76.6%** of total split impurity reduction!

## 12. Overfitting, Underfitting & Bias-Variance
Look at `max_depth=None` (`Train Acc = 1.0000` vs `Test Acc = 0.9123`) — pruning to `max_depth=3` improved unseen Test Accuracy by **+2.6%** while using only 6 features!

## 13. Model Evaluation & Interpretation
Notice that single Decision Trees have high **Log Loss (`1.0624`)** because pure leaves output hard probabilities (`0.0` or `1.0`) — if a test point falls into the wrong pure leaf, Log Loss spikes! Ensembling into **Random Forest** drops Log Loss nearly **10×** down to `0.1112`!

## 14. Interview Questions & Answers

**Q1 (Beginner): What is the difference between Gini Impurity and Entropy?**  
Both measure how mixed the classes are in a node (`0` = completely pure). Gini is slightly faster to compute (no logarithms), and in practice both usually produce very similar trees.

**Q2 (Intermediate): Why does a pruned tree still have much worse Log Loss than Random Forest?**  
Because a single tree's leaves often contain 100% of one class, assigning overconfident probabilities `0.0` or `1.0`. Averaging 200 trees in Random Forest creates smooth, calibrated probabilities.

## 15. Practice Exercises
1. Switch `criterion="gini"` to `criterion="entropy"` in `decision_tree_classification.py` and compare Test Accuracy and F1.
2. Run `loan_decision_classifier.py` and add 4 more realistic rows to see how tree splits adapt.

<details>
<summary>Show Exercise Solutions</summary>

1. Both criteria achieve comparable accuracy on Breast Cancer, sometimes choosing slightly different secondary split features.
2. Adding varied Credit_Score/Income rows shows how `DecisionTreeClassifier` shifts split thresholds and uses multiple features instead of splitting solely on `Income`.

</details>
