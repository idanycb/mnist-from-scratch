import numpy as np
from numpy import ndarray, shape
from typing import Literal, Tuple

class NeuralNetwork:
  def __init__(self, feature_size, hidden_size, output_size):
    self.W1 = self.initializer((feature_size, hidden_size))
    self.b1 = np.zeros((1, hidden_size))

    self.W2 = self.initializer((hidden_size, output_size), "xavier")
    self.b2 = np.zeros((1, output_size))

  def initializer(self, shape: Tuple[int,int], method: Literal["he","xavier"] = "he"):
    fin, fout = shape

    if self.rng is None:
      # Modern API instead of randn
      # Seed ensures same values across runs
      self.rng = np.random.default_rng(24)

    if method == "he":
      return self.rng.standard_normal((fin, fout)) * np.sqrt(2. / fin)
    elif method == "xavier":
      # Using the simplified Xavier since only meant for output layer
      return self.rng.standard_normal((fin, fout)) * np.sqrt(1. / fin)
  
  def forward(self, X):
    # Input -> Hidden
    self.Z1 = np.dot(X, self.W1) + self.b1
    self.A1 = self.relu(self.Z1)

    # Hidden -> Output
    self.Z2 = np.dot(self.A1, self.W2) + self.b2
    self.A2 = self.softmax(self.Z2)
  
  def backward(self, Y_onehot:ndarray, X:ndarray, lr):
    m = X.shape[0]

    # Derivative of Loss wrt Z2
    dZ2 = self.A2 - Y_onehot

    # For the output layer
    dW2 = (1/m) * np.dot(self.A1.T, dZ2)
    db2 = (1/m) * np.sum(dZ2, 0, keepdims=True)

    # For the hidden layer
    dA1 = np.dot(dZ2, self.W2.T)
    dZ1 = dA1 * ( self.Z1 > 0 )
    dW1 = (1/m) * np.dot(X.T, dZ1)
    db1 = (1/m) * np.sum(dZ1, 0, keepdims=True)

    # Update weights
    self.W1 = self.W1 - lr * dW1
    self.b1 = self.b1 - lr * db1

    self.W2 = self.W2 - lr * dW2
    self.b2 = self.b2 - lr * db2
  
  def relu(self, Z) -> ndarray:
    return np.maximum(0, Z)
  
  def softmax(self, Z) -> ndarray:
    # Making the max value 0 and others negative so that exp(Z) doesn't blow up
    Z -= np.max(Z, 1, keepdims=True)
    exp_scores = np.exp(Z)

    return exp_scores / np.sum(exp_scores, 1, keepdims=True)
