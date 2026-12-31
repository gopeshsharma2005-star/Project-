# Ensemble Learning & Boosting Comparisons

This folder preserves your original ensemble learning scripts and links to the standalone Regression and Classification boosting modules.

## Scripts in This Folder

| Script | Description | Status |
| :--- | :--- | :---: |
| [`ensemble_learning.py`](./ensemble_learning.py) | Preserved & upgraded side-by-side comparison of **Bagging**, **AdaBoost**, and **Stacking** (`DecisionTree` + `LogisticRegression` + `KNN`) on the Student Pass/Fail dataset with Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix. | Runnable offline |
| [`xgboost_student_pass.py`](./xgboost_student_pass.py) | Preserved original `XGboost.py` script upgraded with ROC-AUC, Log Loss, and a clean installation prompt when `xgboost` is not installed. | Optional (`xgboost` not installed) |

## Bagging vs. Boosting vs. Stacking at a Glance

- **Bagging (Bootstrap Aggregating):** Trains many models independently in parallel on random subsets of data and averages/votes them → primarily **reduces variance** (e.g., Random Forest).
- **Boosting (AdaBoost / Gradient Boosting / XGBoost / LightGBM):** Trains weak models **sequentially**, each focusing on mistakes made by earlier models → primarily **reduces bias**.
- **Stacking:** Combines *different* algorithm families (e.g., Decision Tree + Logistic Regression + KNN) and trains a final meta-model (`LogisticRegression`) to blend their predictions.

## Related Full Algorithm Guides
- Regression: [Random Forest](../Regression/Random%20Forest%20Regression/README.md) · [Gradient Boosting](../Regression/Gradient%20Boosting%20Regression/README.md) · [AdaBoost](../Regression/AdaBoost%20Regression/README.md) · [XGBoost (Optional)](../Regression/XGBoost%20Regression%20%28Optional%29/README.md) · [LightGBM (Optional)](../Regression/LightGBM%20Regression%20%28Optional%29/README.md)
- Classification: [Random Forest](../Classification/Random%20Forest%20Classification/README.md) · [Gradient Boosting](../Classification/Gradient%20Boosting%20Classification/README.md) · [AdaBoost](../Classification/AdaBoost%20Classification/README.md) · [XGBoost (Optional)](../Classification/XGBoost%20Classification%20%28Optional%29/README.md) · [LightGBM (Optional)](../Classification/LightGBM%20Classification%20%28Optional%29/README.md)
