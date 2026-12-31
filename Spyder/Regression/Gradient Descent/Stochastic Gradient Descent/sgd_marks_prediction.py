import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Hours Studied -> Marks
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([10, 20, 30, 40, 50])

# Scale feature and fit SGDRegressor
model = make_pipeline(
    StandardScaler(),
    SGDRegressor(max_iter=1000, tol=1e-4, learning_rate="constant", eta0=0.01, random_state=42),
)
model.fit(X, y)

y_pred = model.predict(X)
print("R2 Score:", round(r2_score(y, y_pred), 4))
print("Predicted Marks (6 hours):", round(model.predict([[6]])[0], 2))
