# Linear Regression from Scratch (NumPy)

A clean, modular implementation of Linear Regression built from scratch using only NumPy. Supports both the closed-form **Normal Equation** and iterative **Batch Gradient Descent**.

## Project Structure

```text
linear_regression/
├── src_numpy/
│   ├── __init__.py
│   ├── Regression.py      # Core model (Normal Equation & Batch GD)
│   ├── preprocessing.py   # Data scaling & train-test splitting (WIP)
│   └── metrics.py         # Evaluation metrics like MSE & R2 (WIP)
├── tests/
│   └── data.py            # Synthetic dataset generation & solver verification
└── Readme.md
```

## Mathematical Formulation

Given feature matrix $X \in \mathbb{R}^{m \times n}$ and target vector $y \in \mathbb{R}^{m}$:

* **Prediction:**
  $$\hat{y} = Xw + b$$

* **Normal Equation (Closed-Form):**
  $$\theta = (X^T X)^{+} X^T y$$

* **Batch Gradient Descent (MSE Loss):**
  $$w \leftarrow w + \frac{\alpha}{m} X^T (y - \hat{y})$$
  $$b \leftarrow b + \frac{\alpha}{m} \sum_{i=1}^{m} (y_i - \hat{y}_i)$$

## Setup & Usage

### 1. Install Dependencies
```bash
pip install numpy
```

### 2. Run Verification Test
From the root `linear_regression/` directory:
```bash
python -m tests.data
```

### 3. Example Usage
```python
import numpy as np
from src_numpy.Regression import linearRegression

# Generate synthetic data
rng = np.random.default_rng(42)
X = rng.uniform(0, 10, size=(100, 2))
y = X @ np.array([6.0, 7.0]) + 10.0 + rng.normal(0, 0.5, size=100)

# Fit using Normal Equation
model_norm = linearRegression()
model_norm.normal(X, y)

# Fit using Batch Gradient Descent
model_bgd = linearRegression(lr=0.002, epochs=40000)
model_bgd.fit_batch(X, y)
```