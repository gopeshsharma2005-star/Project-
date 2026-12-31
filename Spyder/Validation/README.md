# Model Validation & Cross-Validation

Expanded from your original `About Validation` notes into a practical beginner guide to **reliable model evaluation without data leakage**.

## Scripts in This Folder

| Script | Technique | Status |
| :--- | :--- | :---: |
| [`cross_validation_loocv.py`](./cross_validation_loocv.py) | **Leave-One-Out Cross-Validation (LOOCV)** on the preserved study-hours practice dataset | Runnable offline |
| [`kfold_cross_validation.py`](./kfold_cross_validation.py) | **5-Fold Cross-Validation** (preserved study-hours demo) + **Stratified 5-Fold CV with a leak-free `Pipeline`** on Breast Cancer | Runnable offline |

---

## Why a Single Train/Test Split Isn't Always Enough
A single 80/20 split can get lucky or unlucky depending on which rows land in the test set — especially on small datasets. **Cross-Validation** evaluates your model across multiple splits and reports the **mean and standard deviation** of the score.

## Key Cross-Validation Techniques

1. **K-Fold Cross-Validation (`KFold`):**
   - Splits the dataset into $K$ equal parts (typically $K = 5$ or $K = 10$).
   - Trains on $K - 1$ folds and validates on the remaining 1 fold; repeats $K$ times so every row is validated exactly once.
2. **Stratified K-Fold (`StratifiedKFold` — Best Default for Classification!):**
   - Same as K-Fold, but preserves the exact class balance (e.g., 37% Malignant / 63% Benign) inside every single fold. Always prefer this for classification!
3. **Leave-One-Out Cross-Validation (`LeaveOneOut` / LOOCV):**
   - Special case of K-Fold where $K = n$: 1 row is tested, $n - 1$ rows train.
   - Useful for tiny datasets, but very slow on large datasets and can have higher variance across folds.

## Avoiding Data Leakage During Cross-Validation
**Rule:** Never run `StandardScaler().fit_transform(X)` *before* `cross_val_score()`. Always wrap preprocessing + model inside a Scikit-learn `Pipeline` so each fold fits the scaler **only** on its own training folds!
