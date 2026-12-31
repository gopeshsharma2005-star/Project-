"""
Stochastic Gradient Descent (SGD) — Marks Prediction (Preserved Original)
=========================================================================
Preserves the original SGDRegressor marks example, upgraded with a
StandardScaler pipeline, evaluation metrics, and visualization.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Original practice data: Hours Studied -> Marks
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([10, 20, 30, 40, 50])

# 2. Build a scaled SGDRegressor pipeline
# Scaling helps SGD converge quickly and steadily without oscillating.
model = make_pipeline(
    StandardScaler(),
    SGDRegressor(
        max_iter=1000,
        tol=1e-4,
        learning_rate="constant",
        eta0=0.01,
        random_state=42,
    ),
)

# 3. Train model
model.fit(X, y)

# 4. Evaluate fit on practice points
y_pred = model.predict(X)
print(f"MAE      : {mean_absolute_error(y, y_pred):.4f}")
print(f"RMSE     : {np.sqrt(mean_squared_error(y, y_pred)):.4f}")
print(f"R2 Score : {r2_score(y, y_pred):.4f}")

# 5. Predict marks for 6 hours of study
prediction = model.predict([[6]])[0]
sgd_step = model.named_steps["sgdregressor"]
print(f"\nPredicted Marks (6 hours) : {prediction:.2f}")
print(f"Scaled Weight (m)         : {sgd_step.coef_[0]:.4f}")
print(f"Intercept (c)             : {sgd_step.intercept_[0]:.4f}")

# 6. Plot
plt.figure(figsize=(7, 4.5))
plt.scatter(X, y, color="steelblue", s=60, label="Actual Data")
plt.plot(X, y_pred, color="crimson", linewidth=2, label="SGD Fit")
plt.title("SGDRegressor — Marks Prediction")
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
