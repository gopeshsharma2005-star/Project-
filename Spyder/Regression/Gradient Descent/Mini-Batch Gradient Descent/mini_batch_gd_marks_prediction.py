"""
Mini-Batch Gradient Descent from Scratch — Marks Prediction (Preserved Original)
================================================================================
Preserves the original beginner-friendly NumPy implementation of Mini-Batch
Gradient Descent for linear regression (y = m*x + c), enhanced with MSE
tracking per epoch and a convergence curve plot.
"""

import matplotlib.pyplot as plt
import numpy as np

# 1. Original practice data: Hours Studied (x) -> Marks (y)
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
y = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])

# 2. Initialize parameters
m = 0.0  # Slope
c = 0.0  # Intercept
learning_rate = 0.01
epochs = 60  # Enough epochs for clean convergence
batch_size = 2

mse_history = []

# 3. Mini-Batch Gradient Descent loop
for epoch in range(epochs):
    for i in range(0, len(x), batch_size):
        x_batch = x[i : i + batch_size]
        y_batch = y[i : i + batch_size]

        # Predict using current m and c
        y_pred_batch = m * x_batch + c
        error = y_batch - y_pred_batch

        # Compute gradients of Mean Squared Error with respect to m and c
        dm = -2.0 * np.mean(x_batch * error)
        dc = -2.0 * np.mean(error)

        # Update parameters
        m = m - learning_rate * dm
        c = c - learning_rate * dc

    # Record full-dataset MSE after each epoch
    full_mse = float(np.mean((y - (m * x + c)) ** 2))
    mse_history.append(full_mse)

# 4. Display learned equation and prediction
print("=== FINAL MINI-BATCH GRADIENT DESCENT MODEL ===")
print(f"Slope (m)     : {m:.4f} (true slope = 10.0)")
print(f"Intercept (c) : {c:.4f} (true intercept = 0.0)")
print(f"Final MSE     : {mse_history[-1]:.6f}")
print(f"Equation      : y = {m:.4f} * x + {c:.4f}")

hours = 7.0
prediction = m * hours + c
print(f"\nStudent studied: {hours} hours -> Predicted Marks: {prediction:.2f}")

# 5. Plot loss convergence and fitted line
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(range(1, epochs + 1), mse_history, color="crimson", linewidth=2)
axes[0].set_title("Mini-Batch GD Convergence (MSE vs Epoch)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Mean Squared Error (MSE)")
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].scatter(x, y, color="steelblue", s=60, label="Actual Data")
axes[1].plot(x, m * x + c, color="darkorange", linewidth=2, label="Learned Line")
axes[1].set_title("Fitted Line After Mini-Batch Gradient Descent")
axes[1].set_xlabel("Hours Studied")
axes[1].set_ylabel("Marks")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
