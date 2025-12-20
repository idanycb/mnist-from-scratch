import numpy as np
from numpy import ndarray
from typing import Literal, Tuple


class NeuralNetwork:
    def __init__(self, feature_size, hidden_size, output_size):
        # Modern API instead of randn
        # Seed ensures same values across runs
        self.rng = np.random.default_rng(24)

        self.W1 = self.initializer((feature_size, hidden_size), method="he")
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = self.initializer((hidden_size, output_size), method="std")
        self.b2 = np.zeros((1, output_size))

    def initializer(self, shape: Tuple[int, int], method: Literal["he", "std"] = "he"):
        fin, fout = shape

        if method == "he":
            return self.rng.standard_normal((fin, fout)) * np.sqrt(2.0 / fin)
        elif method == "std":
            # Keeping small standard deviation to avoid early one-hot cross entropies
            return self.rng.standard_normal((fin, fout)) * np.sqrt(0.01)

    def forward(self, X, get_final_out=False):
        # Input -> Hidden
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.relu(self.Z1)

        # Hidden -> Output
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.softmax(self.Z2)

        if get_final_out:
            return self.A2

    def backward(self, Y_onehot: ndarray, X: ndarray, lr):
        m = X.shape[0]

        # Derivative of Loss wrt Z2
        dZ2 = self.A2 - Y_onehot

        # For the output layer
        dW2 = (1 / m) * np.dot(self.A1.T, dZ2)
        db2 = (1 / m) * np.sum(dZ2, 0, keepdims=True)

        # For the hidden layer
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * (self.Z1 > 0)
        dW1 = (1 / m) * np.dot(X.T, dZ1)
        db1 = (1 / m) * np.sum(dZ1, 0, keepdims=True)

        # Update weights
        self.W1 = self.W1 - lr * dW1
        self.b1 = self.b1 - lr * db1

        self.W2 = self.W2 - lr * dW2
        self.b2 = self.b2 - lr * db2

    def save_model(self, filename):
        np.savez(filename, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load_model(self, filename):
        data = np.load(filename)
        self.W1 = data["W1"]
        self.b1 = data["b1"]

        self.W2 = data["W2"]
        self.b2 = data["b2"]

    def relu(self, Z) -> ndarray:
        return np.maximum(0, Z)

    def softmax(self, Z) -> ndarray:
        # Making the max value 0 and others negative so that exp(Z) doesn't blow up
        Z -= np.max(Z, 1, keepdims=True)
        exp_scores = np.exp(Z)

        return exp_scores / np.sum(exp_scores, 1, keepdims=True)
