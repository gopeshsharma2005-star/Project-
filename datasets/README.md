# Datasets Inventory & Provenance

This folder stores datasets used across the repository and honestly tracks the status of external CSV files referenced in earlier local Spyder scripts.

---

## 1. Available Dataset in This Repository

| File | Rows × Columns | Provenance / Source | Used In |
| :--- | :---: | :--- | :--- |
| [`india_crime_data_2014_2023.csv`](./india_crime_data_2014_2023.csv) | 18 × 9 | **Recovered verbatim** from the saved Cell 1 DataFrame output inside the original [`Panda/Project of graphs.ipynb`](../Panda/Project%20of%20graphs.ipynb) notebook (9 Indian states × 2 years: 2014 & 2023 across 7 crime categories). No values were invented or modified. | [`Panda/Project of graphs.ipynb`](../Panda/Project%20of%20graphs.ipynb) |

---

## 2. Built-In Scikit-Learn Datasets Used in Core ML Algorithms

All core Regression and Classification algorithm implementations run **100% offline** using standard datasets bundled directly inside `scikit-learn` (BSD-3-Clause license):

| Scikit-Learn Loader | Task Type | Samples × Features | Domain | Used In |
| :--- | :--- | :---: | :--- | :--- |
| `sklearn.datasets.load_diabetes` | Regression | 442 × 10 | Medical (diabetes disease progression one year after baseline) | Simple Linear, Multiple Linear, Ridge, Lasso, Elastic Net, Decision Tree, Random Forest, KNN, SVR, Gradient Boosting, AdaBoost, XGBoost, LightGBM Regression |
| `sklearn.datasets.load_breast_cancer` | Binary Classification | 569 × 30 | Medical (malignant vs. benign tumor diagnosis) | Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Gaussian Naive Bayes, Gradient Boosting, AdaBoost, XGBoost, LightGBM, LDA, QDA |
| `sklearn.datasets.load_wine` | Multiclass Classification | 178 × 13 | Chemistry (3 Italian wine cultivars) | Multiclass evaluation examples (LDA / QDA / KNN) |
| `sklearn.datasets.make_classification` / `np.sin` | Controlled Teaching Demos | Configurable | Synthetic teaching data (clearly labeled in code) | Polynomial Regression (underfitting vs. overfitting curve), Class Imbalance demonstrations, Multinomial/Bernoulli Naive Bayes text/binary demos |

---

## 3. Missing Original External CSV Files (Not Fabricated)

The following three local CSV files were originally referenced via machine-specific paths (`C:\Users\gopes\Downloads\...`) in earlier Spyder scripts, but were **not uploaded** to the GitHub repository. Rather than fabricating fake CSV files, the preserved scripts have been updated to look for them cleanly in this `datasets/` folder and display a clear message if they are missing:

| Expected File Path | Expected Columns | Referenced By (Preserved Original Scripts) |
| :--- | :--- | :--- |
| `datasets/SE.csv` | `YearsExperience`, `Salary` | `Simple Linear Regression/salary_experience_prediction.py`, `KNN Regression/knn_regression_salary.py`, `Support Vector Regression (SVR)/svr_salary_estimate.py`, `Gradient Descent/Stochastic Gradient Descent/sgd_salary_prediction.py` |
| `datasets/Petrol_Price_1_Year_Dataset.csv` | Date/Index, Crude Oil Price, Petrol Price | `Simple Linear Regression/petrol_price_prediction.py`, `Decision Tree Regression/petrol_decision.py`, `KNN Regression/knn_regression_petrol_price.py`, `Support Vector Regression (SVR)/svr_petrol_prediction.py` |
| `datasets/mlr.csv` | `R&D Spend`, `Administration`, `Marketing Spend`, `State`, `Profit` | `Multiple Linear Regression/profit_prediction.py` |

### How to Enable Those Preserved Scripts

Simply copy your original `SE.csv`, `Petrol_Price_1_Year_Dataset.csv`, and `mlr.csv` files into this `datasets/` directory and run any of the preserved scripts — no code edits are required because they use relative `pathlib` paths.
