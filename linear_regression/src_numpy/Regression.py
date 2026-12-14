# in this example we will try to predict weights via stochastic linear regression as well as normal equation
import numpy as np


class linearRegression:
    def __init__(self, lr=0.001, epochs=40000):
        self.weights = None
        self.bias = None
        self.lr = lr
        self.epochs = epochs

    def __add_bias(self, X):
        ones = np.ones([X.shape[0], 1])
        return np.hstack((ones, X))

    # Normal equation
    def normal(self, X, y):
        X_b = self.__add_bias(X)
        theta = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
        self.bias = theta[0]
        self.weights = theta[1:]

    # Batch gradient descent
    def Bgd(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0

        for _ in range(self.epochs):
            y_hat = X @ self.weights + self.bias
            self.weights = self.weights + \
                (self.lr/n_samples) * (X.T @ (y - y_hat))
            self.bias = self.bias + (self.lr/n_samples) * np.sum((y-y_hat))
