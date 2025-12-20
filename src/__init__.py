import numpy as np


def relu(self, Z) -> np.ndarray:
    return np.maximum(0, Z)


def softmax(self, Z) -> np.ndarray:
    # Making the max value 0 and others negative so that exp(Z) doesn't blow up
    Z -= np.max(Z, 1, keepdims=True)
    exp_scores = np.exp(Z)

    return exp_scores / np.sum(exp_scores, 1, keepdims=True)
