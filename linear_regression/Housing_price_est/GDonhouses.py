# Here we will use Stochastic Gradient descent on Housing prices in California via pandas and numpy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("tests/Housing Dataset.csv")
df = df.dropna()
feature_cols = ["housing_median_age", "total_rooms",
                "total_bedrooms", "population", "households", "median_income"]
X = df[feature_cols].to_numpy(dtype=float)
y = df["median_house_value"].to_numpy(dtype=float)

# 80/20 train/test split
rng = np.random.default_rng(45)
perms = rng.permutation(len(X))
split = int(0.8 * len(X))

X_train, X_test = X[perms[:split]], X[perms[split:]]
y_train, y_test = y[perms[:split]], y[perms[split:]]

# standardizing training data
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train_s = (X_train - mean) / std
X_test_s = (X_test - mean) / std

# stochastic gradient descent


def sgd(X, y, lr, epochs):
    nRows, nCols = X.shape
    weights = np.zeros(nCols, dtype=float)
    bias = 0.0
    loss_history = []
    rng = np.random.default_rng(45)

    for _ in range(epochs):
        indices = rng.permutation(nRows)
        for i in indices:
            xi = X[i]
            yi = y[i]
            y_pred = np.dot(xi, weights)+bias
            error = yi - y_pred
            weights += lr * error * xi
            bias += lr * error

        preds = X @ weights + bias
        mse = np.mean((y - preds) ** 2)
        loss_history.append(mse)

    return weights, bias, loss_history


# training data
weights, bias, loss_history = sgd(X_train_s, y_train, lr=0.001, epochs=25)

# evaluation
y_pred = X_test_s @ weights + bias
mse = np.mean((y_test - y_pred) ** 2)

print(f"weights:{weights} \n Bias:{bias} \n MSE:{mse}")

# Visualizations via matplotlib
figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(
    range(1, len(loss_history) + 1), loss_history, marker="o", markersize=4
)
axes[0].set_title("SGD Training Loss (MSE)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE")
axes[0].grid(alpha=0.3)

axes[1].scatter(y_test, y_pred, alpha=0.2, s=10)
lims = [
    min(y_test.min(), y_pred.min()),
    max(y_test.max(), y_pred.max()),
]
axes[1].plot(lims, lims, "r--", linewidth=1.5, label="Perfect fit")
axes[1].set_title("Actual vs. Predicted MedHouseVal")
axes[1].set_xlabel("Actual MedHouseVal")
axes[1].set_ylabel("Predicted MedHouseVal")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()
