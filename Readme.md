# MNIST From Scratch: NumPy vs. PyTorch

**Project Goal:** Demystifying the "Black Box" of Deep Learning by building a Multi-Layer Perceptron (MLP) entirely from scratch using raw NumPy, and then refactoring it to PyTorch for production-grade performance.

## 🚀 Implementations

| Feature | `src/models/mlp_numpy.py` (NumPy) | `src/models/mlp_torch.py` (PyTorch) |
| :--- | :--- | :--- |
| **Core Logic** | Manual Matrix Math & Calculus | `torch.nn.Linear` & Autograd |
| **Backprop** | Manual Chain Rule derivation | Automatic Differentiation |
| **Optimization** | Stochastic Gradient Descent (SGD) | Adam Optimizer |
| **Data Loading** | Custom Binary Parser (`struct`) | `torch.utils.data.DataLoader` |
| **Performance** | ~97.97% Accuracy - 29 Epochs (CPU) | ~98.0%+ Accuracy - 11 Epochs (GPU) |

## 🛠️ Quick Start

### Prerequisites
*   Python 3.x
*   Virtual environment (recommended)
  
### 1.  Create and activate a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Linux/macOS
# .venv\Scripts\activate   # On Windows
```

### 2.1 The Barebones Mode (NumPy)
Runs the raw math implementation with early stopping.
```bash
python -m src.train
```

### 2.2 The Production Mode (PyTorch)
Runs the GPU-accelerated version with early stopping.

```bash
python -m src.train_torch
```