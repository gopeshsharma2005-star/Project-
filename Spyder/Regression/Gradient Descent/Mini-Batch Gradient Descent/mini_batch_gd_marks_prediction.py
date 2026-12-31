import matplotlib.pyplot as plt
import numpy as np

# Sample data: Hours Studied (x) -> Marks (y)
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
y = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])

m = 0.0  # Slope
c = 0.0  # Intercept
learning_rate = 0.01
epochs = 60
batch_size = 2

# Mini-Batch Gradient Descent
for _ in range(epochs):
    for i in range(0, len(x), batch_size):
        x_batch = x[i : i + batch_size]
        y_batch = y[i : i + batch_size]

        error = y_batch - (m * x_batch + c)
        dm = -2.0 * np.mean(x_batch * error)
        dc = -2.0 * np.mean(error)

        m = m - learning_rate * dm
        c = c - learning_rate * dc

print("Slope (m):", round(m, 4))
print("Intercept (c):", round(c, 4))
print("Predicted Marks (7 hours):", round(m * 7 + c, 2))

plt.scatter(x, y, color="steelblue", label="Actual")
plt.plot(x, m * x + c, color="red", label="Fitted Line")
plt.title("Mini-Batch Gradient Descent")
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.legend()
plt.show()
