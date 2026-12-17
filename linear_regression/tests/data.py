import numpy as np
from Regression_from_scratch.Regression import linearRegression
# random data generation via fixed seed
rng = np.random.default_rng(seed=50)

# 2D Feature matrix for y = mx + b
X = rng.uniform(0, 50, size=(100, 2))

true_weights = np.array([6, 7])
true_bias = 10
# adding noise to the uniform data
noise = rng.normal(0, 0.5, size=100)

y = X @ true_weights + true_bias + noise

# weights from regression
n_model = linearRegression()
n_model.normal(X, y)
print(
    f"Normal Eqn : Weights: {n_model.weights}, Bias: {n_model.bias:.4f}"
)

B_model = linearRegression()
B_model.Bgd(X, y)
print(
    f"Batch GD   -> Weights: {B_model.weights}, Bias:"
    f" {B_model.bias:.4f}"
)
