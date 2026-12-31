# Naive Bayes Classification (Gaussian, Multinomial & Bernoulli)

> **Category:** Probabilistic Classifier Family (3 Distinct Variants)  
> **Runnable Script:** [`naive_bayes_classification.py`](./naive_bayes_classification.py)

---

## 1. What Is Naive Bayes?
Naive Bayes is a super-fast probabilistic classifier based on **Bayes' Theorem**. It calculates the probability of each class given the observed features — making the "naive" simplifying assumption that all features are **conditionally independent** given the class.

### Choosing the Right Variant
| Variant | Best Input Feature Type | Example Use Case |
| :--- | :--- | :--- |
| **GaussianNB** | Continuous numeric measurements (assumed roughly bell-shaped per class) | Medical lab tests (Breast Cancer dataset) |
| **MultinomialNB** | Discrete non-negative counts / frequencies | Word counts (`CountVectorizer`) for Spam/Topic classification |
| **BernoulliNB** | Binary `0` / `1` presence/absence flags | Whether specific keywords appear at all (`binary=True`) |

## 2. Why Was It Developed?
Calculating full joint probabilities across 30 or 10,000 features simultaneously requires astronomical amounts of data. By assuming conditional independence, Naive Bayes reduces training to simple fast per-feature averages/counts — working brilliantly even with tiny datasets or huge text vocabularies!

## 3. How Does It Work Internally (Step by Step)?
1. Estimate each class's **prior probability** $P(y)$ from training frequencies.
2. Estimate each feature's **likelihood** $P(x_j \mid y)$ separately per class:
   - GaussianNB: mean $\mu_{j,y}$ and variance $\sigma^2_{j,y}$ of a bell curve.
   - MultinomialNB: word frequency proportions with **Laplace smoothing (`alpha`)**.
   - BernoulliNB: probability of `1` vs `0` for each binary feature.
3. Multiply the prior by all feature likelihoods (in log-space to avoid underflow) and pick the highest-probability class!

## 4. Mathematical Intuition & Essential Formula
Bayes' Theorem with conditional independence:

$$P(y \mid x_1, \dots, x_p) \propto P(y) \prod_{j=1}^{p} P(x_j \mid y)$$

Laplace smoothing (prevents a single unseen word from multiplying the entire probability by `0`!):

$$P(\text{word}_j \mid y) = \frac{\text{count}(\text{word}_j, y) + \alpha}{\text{total words in class } y + \alpha \cdot V}$$

## 5. Important Parameters
- `GaussianNB(var_smoothing=1e-9)`: Adds a tiny stability buffer to variances.
- `MultinomialNB(alpha=1.0)` / `BernoulliNB(alpha=1.0)`: Smoothing parameter (`alpha=1.0` = Laplace smoothing).

## 6. When to Use It & When NOT to Use It
- **Use it when:** Text classification (spam, sentiment, news topics), very high-dimensional sparse data, real-time low-latency baselines, or small training sets.
- **Do NOT use it when:** Features are strongly correlated AND you need accurate calibrated probabilities (Naive Bayes tends to output extreme `0.0001` or `0.9999` probabilities!).

## 7. Assumptions & Limitations
- **Strong independence assumption:** Rarely strictly true in real data (e.g., `mean radius`, `mean perimeter`, and `mean area` are heavily correlated!), which makes predicted probabilities overconfident even when class predictions are still quite accurate!
- **Zero-frequency problem:** Solved cleanly by Laplace smoothing (`alpha > 0`).

## 8. Real-World Example & Relatable Analogy
- **Real-world example:** Classic email spam filters ("free" + "lottery" + "claim" → 99.9% Spam), document categorization, fast medical screening baseline.
- **Analogy:** Guessing whether a fruit is an apple by scoring its color, roundness, and crunchiness **independently** and multiplying those clues together.

## 9. Small Numerical Example
Suppose 50% of emails are Spam ($P(\text{Spam})=0.5$). The word `"free"` appears in 80% of spam emails and 5% of ham emails:
$$P(\text{Spam} \mid \text{"free"}) = \frac{0.5 \times 0.80}{0.5 \times 0.80 + 0.5 \times 0.05} = \frac{0.40}{0.425} \approx 94.1\%$$

## 10. Python Implementation Walkthrough (`naive_bayes_classification.py`)
- **Part 1 (`GaussianNB`):** Trains on continuous features of `load_breast_cancer` (stratified 80/20 split) and computes full metrics + Confusion Matrix.
- **Part 2 (`MultinomialNB`):** Builds a `Pipeline([CountVectorizer(), MultinomialNB(alpha=1.0)])` on a teaching SMS Spam/Ham corpus using word counts.
- **Part 3 (`BernoulliNB`):** Builds a `Pipeline([CountVectorizer(binary=True), BernoulliNB(alpha=1.0)])` using binary word presence/absence.

## 11. Output & What the Model Learned (Verified Run)
- **GaussianNB (Breast Cancer — 114 test rows):** Accuracy `0.9386`, Precision `0.9452`, Recall `0.9583`, F1 `0.9517`, **ROC-AUC `0.9878`**, PR-AUC `0.9926`, Log Loss `0.3713`.
- **MultinomialNB & BernoulliNB (Teaching Spam/Ham Demo):** `1.0000` on the 4-message test split; accurately classifies `'claim your free cash prize now' -> SPAM` and `'let us finish the python homework tomorrow' -> HAM`.
- **Key observation:** Notice GaussianNB achieved strong **ROC-AUC (`0.9878`)** in milliseconds with **zero hyperparameters tuned**, while its **Log Loss (`0.3713`)** is higher than Logistic Regression (`0.0777`) because correlated tumor features violate conditional independence!

## 12. Overfitting, Underfitting & Bias-Variance
Naive Bayes has **higher bias** (due to the independence assumption) and **very low variance** — making it surprisingly resistant to overfitting even on small datasets!

## 13. Model Evaluation & Interpretation
Pay attention to the contrast between **ROC-AUC (`0.9878`, ranking quality)** and **Log Loss (`0.3713`, probability calibration)** — Naive Bayes ranks classes well, even when raw probabilities are overconfident.

## 14. Interview Questions & Answers

**Q1 (Beginner): Why is it called "Naive" Bayes?**  
Because it makes the naive simplifying assumption that every input feature is completely independent of every other feature given the class label.

**Q2 (Intermediate): Why is Laplace smoothing (`alpha=1.0`) essential in Multinomial Naive Bayes?**  
If a test email contains a word that never appeared in spam training emails, its raw likelihood would be `0`, multiplying the entire spam probability to `0` regardless of all other words! Adding `alpha` keeps every probability smoothly above zero.

## 15. Practice Exercises
1. In `naive_bayes_classification.py`, add 4 trickier messages (like `"free python notes for class tomorrow"`) to the spam demo and see how `MultinomialNB` vs. `BernoulliNB` behaves.
2. Wrap `GaussianNB()` in `CalibratedClassifierCV` and see if Breast Cancer Log Loss improves below `0.3713`.

<details>
<summary>Show Exercise Solutions</summary>

1. Adding ambiguous messages containing both spam-like (`"free"`) and ham-like (`"python"`, `"class"`) words demonstrates how Bayes' rule balances opposing word evidence.
2. Probability calibration (`CalibratedClassifierCV(GaussianNB())`) typically reduces Naive Bayes's overconfidence and lowers Log Loss substantially.

</details>
