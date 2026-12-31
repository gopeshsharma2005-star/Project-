# Classification Curriculum & Evaluation Guide

Classification predicts a **discrete category or class label** (such as Malignant vs. Benign tumor, Spam vs. Ham, Loan Approved vs. Rejected, or Wine Cultivar A/B/C).

All 10 core algorithms below have been executed and verified with `C:\Users\dushy\anaconda3\python.exe` on the exact same **stratified 80/20 split (`random_state=42`)** of Scikit-learn's built-in Breast Cancer Wisconsin dataset (`569 samples × 30 features`; `114` test rows: `42` Malignant, `72` Benign).

---

## Verified Algorithm Comparison (Breast Cancer Dataset — 114 Test Samples)

| # | Algorithm | Type | Runnable Script | Guide | Accuracy | Precision | Recall | F1 | ROC-AUC | Log Loss | Status |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Logistic Regression** | Core Linear | [`logistic_regression.py`](./Logistic%20Regression/logistic_regression.py) | [Guide](./Logistic%20Regression/README.md) | **0.9825** | **0.9861** | 0.9861 | 0.9861 | 0.9954 | **0.0777** | Executed |
| 2 | **KNN Classification** | Instance-Based (`K=3`) | [`knn_classification.py`](./KNN%20Classification/knn_classification.py) | [Guide](./KNN%20Classification/README.md) | **0.9825** | 0.9730 | **1.0000** | **0.9863** | 0.9831 | 0.3838 | Executed |
| 3 | **Support Vector Machine (SVM)** | Kernel (`linear, C=0.1`) | [`svm_classification.py`](./Support%20Vector%20Machine%20%28SVM%29/svm_classification.py) | [Guide](./Support%20Vector%20Machine%20%28SVM%29/README.md) | **0.9825** | **0.9861** | 0.9861 | 0.9861 | 0.9937* | 0.0892* | Executed |
| 4 | **Decision Tree Classification** | Core Tree (`max_depth=3`) | [`decision_tree_classification.py`](./Decision%20Tree%20Classification/decision_tree_classification.py) | [Guide](./Decision%20Tree%20Classification/README.md) | 0.9386 | 0.9452 | 0.9583 | 0.9517 | 0.9439 | 1.0624 | Executed |
| 5 | **Random Forest Classification** | Ensemble (Bagging) | [`random_forest_classification.py`](./Random%20Forest%20Classification/random_forest_classification.py) | [Guide](./Random%20Forest%20Classification/README.md) | 0.9561 | 0.9589 | 0.9722 | 0.9655 | 0.9944 | 0.1112 | Executed |
| 6 | **Naive Bayes** *(Gaussian, Multinomial, Bernoulli)* | Probabilistic Family | [`naive_bayes_classification.py`](./Naive%20Bayes/naive_bayes_classification.py) | [Guide](./Naive%20Bayes/README.md) | 0.9386 | 0.9452 | 0.9583 | 0.9517 | 0.9878 | 0.3713 | Executed |
| 7 | **Gradient Boosting Classification** | Ensemble (Boosting) | [`gradient_boosting_classification.py`](./Gradient%20Boosting%20Classification/gradient_boosting_classification.py) | [Guide](./Gradient%20Boosting%20Classification/README.md) | 0.9474 | 0.9459 | 0.9722 | 0.9589 | 0.9924 | 0.1077 | Executed |
| 8 | **AdaBoost Classification** | Ensemble (Boosting) | [`adaboost_classification.py`](./AdaBoost%20Classification/adaboost_classification.py) | [Guide](./AdaBoost%20Classification/README.md) | 0.9561 | 0.9467 | 0.9861 | 0.9660 | 0.9835 | 0.3829 | Executed |
| 9 | **XGBoost Classification** | Optional Extension | [`xgboost_classification.py`](./XGBoost%20Classification%20%28Optional%29/xgboost_classification.py) | [Guide](./XGBoost%20Classification%20%28Optional%29/README.md) | — | — | — | — | — | — | Optional (`xgboost` not installed) |
| 10 | **LightGBM Classification** | Optional Extension | [`lightgbm_classification.py`](./LightGBM%20Classification%20%28Optional%29/lightgbm_classification.py) | [Guide](./LightGBM%20Classification%20%28Optional%29/README.md) | — | — | — | — | — | — | Optional (`lightgbm` not installed) |
| 11 | **Linear Discriminant Analysis (LDA)** | Generative Linear | [`lda_classification.py`](./Linear%20Discriminant%20Analysis%20%28LDA%29/lda_classification.py) | [Guide](./Linear%20Discriminant%20Analysis%20%28LDA%29/README.md) | 0.9561 | 0.9467 | 0.9861 | 0.9660 | 0.9924 | 0.1012 | Executed |
| 12 | **Quadratic Discriminant Analysis (QDA)** | Generative Quadratic | [`qda_classification.py`](./Quadratic%20Discriminant%20Analysis%20%28QDA%29/qda_classification.py) | [Guide](./Quadratic%20Discriminant%20Analysis%20%28QDA%29/README.md) | 0.9649 | 0.9595 | 0.9861 | 0.9726 | **0.9967** | 0.0884 | Executed |

*\*Inside `svm_classification.py`, `linear (C=1.0)` also achieved `ROC-AUC = 0.9964` and `Log Loss = 0.0783` with just 32 Support Vectors.*  
*Also see the relocated preserved script [`Decision Tree Classification/loan_decision_classifier.py`](./Decision%20Tree%20Classification/loan_decision_classifier.py).*

---

## Understanding Classification Metrics & Why Accuracy Can Mislead

### The Class Imbalance Trap
Suppose you build a credit-card fraud detector where **99.5% of transactions are legitimate** and only **0.5% are fraud**. A completely useless model that predicts *"Legitimate"* for **every single transaction** gets **99.5% Accuracy** — while catching **0% of actual fraud**!

That is why you should NEVER evaluate a classifier using Accuracy alone:

| Metric | Formula / Meaning | Why It Matters |
| :--- | :--- | :--- |
| **Confusion Matrix** | Table of `TN`, `FP`, `FN`, `TP` | Shows *exact error types* — whether mistakes are False Alarms (FP) or Missed Detections (FN). |
| **Accuracy** | $\frac{TP + TN}{TP + TN + FP + FN}$ | Only reliable when classes are roughly balanced AND both error types have equal cost. |
| **Precision** | $\frac{TP}{TP + FP}$ | *"Of all predicted positives, how many were truly positive?"* Critical when **False Positives are costly** (e.g., marking an important job offer email as Spam). |
| **Recall (Sensitivity)** | $\frac{TP}{TP + FN}$ | *"Of all actual positives, how many did we catch?"* Critical when **False Negatives are dangerous** (e.g., missing cancer or fraud). |
| **F1-Score** | $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ | Harmonic mean of Precision & Recall — punishes models that cheat on one at the expense of the other. |
| **ROC-AUC** | Area under TPR vs. FPR curve | Threshold-free measure of how well the model ranks positives above negatives (`0.5` = random, `1.0` = perfect). |
| **Precision-Recall (PR-AUC)** | Area under Precision vs. Recall curve | **More informative than ROC-AUC on severely imbalanced datasets** because it ignores easy True Negatives. |
| **Log Loss** | $-\frac{1}{n}\sum [y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)]$ | Rewards accurate, well-calibrated probabilities and heavily punishes confident wrong predictions (`lower is better`). |
