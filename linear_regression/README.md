# Linear Regression (From Scratch & Scikit-Learn)



## Project Structure

```text
linear_regression/
├── Housing_price_est/          # NumPy SGD on real-world California Housing data
│   ── GDonhouses.py            # Pandas loading, Z-score scaling, SGD, & Matplotlib plots
├── Proper_hou_est/             # Scikit-Learn scalable ML pipeline
│   ├── preprocessing.py        # ColumnTransformer, FunctionTransformer (ratios), imputation, scaling
│   ├── metrics.py              # GridSearchCV tuning & evaluation (RMSE, MAE, R²)
│   └── model.py                # End-to-end Pipeline execution & Matplotlib visualization
├── Regression_from_scratch/    # Core NumPy implementation (Normal Equation & Batch GD)
│   ├── Regression.py
├── tests/                      # Shared dataset & synthetic data verification
│   ├── data.py                 # Synthetic data generation & solver verification
│   └── Housing Dataset.csv
└── README.md
```


## Components Overview

### 1. `Regression_from_scratch/` (NumPy on Synthetic Data)
Implements core linear regression solvers from first principles—closed-form **Normal Equation** and vectorized **Batch Gradient Descent**—verified against synthetic data in `tests/data.py`.

### 2. `Housing_price_est/` (NumPy SGD on California Housing)
Applies **Stochastic Gradient Descent (SGD)** directly to `tests/Housing Dataset.csv` using NumPy, Pandas, and Matplotlib:
* 80/20 reproducible train/test split (`np.random.default_rng`)
* Manual Z-score standardization fitted strictly on training statistics
* Prints learned weights, bias, and test MSE
* Plots both the **SGD Training Loss (MSE)** curve and **Actual vs. Predicted** values

**Features used:** `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`  
**Target:** `median_house_value`

### 3. `Proper_hou_est/` (Scikit-Learn Pipeline)
A modular, leak-free scikit-learn workflow using **`HistGradientBoostingRegressor`** for accurate non-linear predictions on California Housing:

* **`preprocessing.py`**: Chains `SimpleImputer` (median for numeric, most frequent for categorical), `FunctionTransformer` (domain ratios: `room_per_houses`, `bedrooms_per_room`, `population_per_household`), `StandardScaler`, and `OneHotEncoder` inside a `ColumnTransformer`. Keeps `X` as a pandas DataFrame so column names are preserved for custom ratio engineering.
* **`metrics.py`**:
  * `hyperparams(pipe)`: Wraps the `Pipeline` in `GridSearchCV` (5-fold CV, `n_jobs=-1`, `return_train_score=True`), tuning `model__learning_rate`, `model__max_iter`, `model__max_leaf_nodes`, and `model__l2_regularization`. Tracks `rmse` (`neg_root_mean_squared_error`) and `r2`, refitting on the lowest RMSE.
  * `model_evaluation(grid, X_test, y_test)`: Prints best parameters, train vs. validation RMSE, and returns final test-set **RMSE**, **MAE**, and **$R^2$**.
* **`model.py`**: Combines `prep` and `HistGradientBoostingRegressor` in a `Pipeline` (letting `GridSearchCV` fit preprocessing strictly inside each CV fold to prevent data leakage), runs evaluation, and plots an **Actual vs. Predicted** scatter plot with a $y = x$ reference line in Matplotlib.

## Model Results (`Proper_hou_est`)

Evaluated on the California Housing test set (using the 6 numeric features + `ocean_proximity` categorical feature, target in USD):

| Metric | Value |
| :--- | :--- |
| **Train RMSE** | `$47,754.69` |
| **Validation RMSE (CV)** | `$57,561.67` |
| **Test RMSE** | `$58,327.33` |
| **Test MAE** | `$40,651.25` |
| **Test $R^2$** | `0.7471` |

*(Note: Errors are in US dollars matching `median_house_value`, which ranges from ~$15k to $500k. Adding `latitude` and `longitude` is the next planned step to reduce geographic error further.)*

## Setup & Usage

### 1. Install Dependencies
```powershell
pip install numpy pandas matplotlib scikit-learn
```

### 2. Run from the `linear_regression/` Root Directory

* **Synthetic Data Verification (Normal Equation & Batch GD):**
  ```powershell
  python -m tests.data
  ```

* **NumPy SGD on California Housing:**
  ```powershell
  python Housing_price_est/GDonhouses.py
  ```

* **Scikit-Learn Pipeline (`Proper_hou_est`):**
  ```powershell
  python -m Proper_hou_est.model
  ```
  *(Using `-m` ensures both package imports inside `Proper_hou_est` and the `tests/Housing Dataset.csv` relative path resolve cleanly from the root folder.)*