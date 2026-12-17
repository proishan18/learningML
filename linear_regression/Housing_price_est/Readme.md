# Linear Regression from Scratch (NumPy)

A modular implementation of Linear Regression built from scratch using NumPy. Includes closed-form **Normal Equation**, vectorized **Batch Gradient Descent**, and **Stochastic Gradient Descent (SGD)** applied to the California Housing dataset with convergence visualizations.

## Project Structure

```text
linear_regression/
├── src_numpy/
│   ├── __init__.py
│   ├── Regression.py      # Core model (Normal Equation & Batch GD)
│   └── GDonhouses.py      # SGD on California Housing dataset (Pandas + Matplotlib)
├── tests/
│   ├── data.py            # Synthetic data generation & solver verification
│   └── Housing Dataset.csv
├── .gitignore
└── README.md
```

## Mathematical Formulation

Given feature matrix $X \in \mathbb{R}^{m \times n}$ and target vector $y \in \mathbb{R}^{m}$:

* **Prediction:**
  $$\hat{y} = Xw + b$$

* **Normal Equation (Closed-Form):**
  $$\theta = (X^T X)^{+} X^T y$$

* **Batch Gradient Descent (MSE Loss):**
  $$w \leftarrow w + \frac{\alpha}{m} X^T (y - \hat{y}), \qquad b \leftarrow b + \frac{\alpha}{m} \sum_{i=1}^{m} (y_i - \hat{y}_i)$$

* **Stochastic Gradient Descent (per sample $i$):**
  $$w \leftarrow w + \alpha (y_i - \hat{y}_i) x_i, \qquad b \leftarrow b + \alpha (y_i - \hat{y}_i)$$

## Setup & Usage

### 1. Install Dependencies
```bash
pip install numpy pandas matplotlib
```

### 2. Run Synthetic Data Verification (Normal Equation & Batch GD)
From the `linear_regression/` directory:
```bash
python -m tests.data
```

### 3. Run SGD on California Housing Dataset
Loads the CSV with Pandas, performs an 80/20 train-test split, applies Z-score standardization using only training statistics, runs SGD, prints weights/bias/MSE, and plots both the training loss curve and Actual vs. Predicted values:
```bash
python src_numpy/GDonhouses.py
```

**Features used:** `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`  
**Target:** `median_house_value`

## Notes
* Feature standardization (`(X - mean) / std`) is applied using training-set statistics only to prevent data leakage and avoid gradient overflow in SGD/BGD.
* Random number generators are seeded with `np.random.default_rng(...)` for reproducible splits and row shuffling.