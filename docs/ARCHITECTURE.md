# Network Architecture & Math

## 🧠 Model Design (MLP)
We use a simple 2-layer Feed-Forward Network (Perceptron).

**Input Layer:** 784 neurons (28x28 pixels flattened)
**Hidden Layer:** 128 neurons (ReLU Activation)
**Output Layer:** 10 neurons (Softmax Probability Distribution)

### Matrix Dimensions Cheat Sheet

| Variable | Shape | Description |
| :--- | :--- | :--- |
| $X$ (Input) | $(m, 784)$ | Flattened batch of images |
| $W_1$ | $(784, 128)$ | Weights: Input $\to$ Hidden |
| $b_1$ | $(1, 128)$ | Bias: Hidden Layer |
| $Z_1$ | $(m, 128)$ | Pre-activation: $X \cdot W_1 + b_1$ |
| $A_1$ | $(m, 128)$ | Activated: $\text{ReLU}(Z_1)$ |
| $W_2$ | $(128, 10)$ | Weights: Hidden $\to$ Output |
| $Z_2$ | $(m, 10)$ | Raw Logits: $A_1 \cdot W_2 + b_2$ |
| $A_2$ | $(m, 10)$ | Probabilities: $\text{Softmax}(Z_2)$ |

---

## 📐 The Math (Derivations)

### Forward Pass
$$Z_1 = X \cdot W_1 + b_1$$
$$A_1 = \text{max}(0, Z_1) \quad (\text{ReLU})$$
$$Z_2 = A_1 \cdot W_2 + b_2$$
$$A_2 = \text{Softmax}(Z_2)$$

### Backward Pass (Gradients)
Derived using the Chain Rule for Cross-Entropy Loss ($L$).

**Layer 2 (Output):**
$$dZ_2 = A_2 - Y_{\text{onehot}}$$
$$dW_2 = \frac{1}{m} (A_1^T \cdot dZ_2)$$
$$db_2 = \frac{1}{m} \sum dZ_2$$

**Layer 1 (Hidden):**
$$dA_1 = dZ_2 \cdot W_2^T$$
$$dZ_1 = dA_1 \odot \mathbb{I}(Z_1 > 0) \quad (\text{ReLU derivative mask})$$
$$dW_1 = \frac{1}{m} (X^T \cdot dZ_1)$$
$$db_1 = \frac{1}{m} \sum dZ_1$$

---

## ⚙️ Key Decisions

1.  **He Initialization:** Used because we use ReLU. Standard random init causes vanishing gradients.
    * Formula: `np.random.randn(n_in, n_out) * sqrt(2/n_in)`
2.  **Softmax Stability:** Subtracted `max(z)` from logits before exponentiating to prevent floating-point overflow (`NaN`).