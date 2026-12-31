# Gradient Descent Optimization (Mini-Batch & Stochastic)

This folder preserves your hands-on learning scripts exploring **how linear regression actually learns its slope (`m`) and intercept (`c`)** under the hood using Gradient Descent.

## Included Scripts

| Script | Method | Dataset | Status |
| :--- | :--- | :--- | :---: |
| [`Mini-Batch Gradient Descent/mini_batch_gd_marks_prediction.py`](./Mini-Batch%20Gradient%20Descent/mini_batch_gd_marks_prediction.py) | From-scratch NumPy Mini-Batch GD (`batch_size=2`) | Inline practice data (Hours Studied vs. Marks) | Runnable offline |
| [`Stochastic Gradient Descent/sgd_marks_prediction.py`](./Stochastic%20Gradient%20Descent/sgd_marks_prediction.py) | Scikit-learn `SGDRegressor` with `StandardScaler` | Inline practice data (Hours Studied vs. Marks) | Runnable offline |
| [`Stochastic Gradient Descent/sgd_salary_prediction.py`](./Stochastic%20Gradient%20Descent/sgd_salary_prediction.py) | Scikit-learn `SGDRegressor` with `StandardScaler` | Requires `datasets/SE.csv` (original local file) | Missing external CSV |

## Intuition: Batch vs. Mini-Batch vs. Stochastic Gradient Descent

Imagine walking down a foggy hill to find the lowest point (minimum error):

- **Batch Gradient Descent:** Looks at *every single row* in the dataset before taking one step. Very smooth, but slow on huge datasets.
- **Stochastic Gradient Descent (SGD):** Updates weights after *one row at a time*. Very fast on millions of rows, but noisy (zig-zags around the minimum).
- **Mini-Batch Gradient Descent:** Updates weights using small chunks (e.g., 2, 32, or 64 rows at a time). Combines speed and stability — the standard approach in deep learning and large-scale ML.

### Key Update Rule

For Mean Squared Error (MSE) on a line $y = mx + c$:

$$m \leftarrow m - \eta \cdot \frac{\partial \text{MSE}}{\partial m}, \qquad c \leftarrow c - \eta \cdot \frac{\partial \text{MSE}}{\partial c}$$

where $\eta$ is the **learning rate** (`learning_rate` / `eta0`).

- Too small $\eta$: training crawls slowly.
- Too large $\eta$: updates overshoot the minimum and explode!
- **Always scale features (`StandardScaler`)** before running `SGDRegressor` so gradients stay balanced across features.
