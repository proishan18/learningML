import pandas as pd
import matplotlib.pyplot as plt
from Proper_hou_est.preprocessing import prep_data
from Proper_hou_est.metrics import hyperparams
from Proper_hou_est.metrics import model_evaluation

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor

df = pd.read_csv("tests/Housing Dataset.csv")
feature_cols = [
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]
cat_cols = ["ocean_proximity"]
# keep as DataFrame so column names stay intact
X = df[feature_cols + cat_cols]
y = df["median_house_value"].to_numpy(dtype=float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=7, test_size=0.2)


prep = prep_data(num_cols=feature_cols, cat_cols=cat_cols, scaler="standard")

met_pipe = Pipeline(
    steps=[
        ("scale", prep),
        ("model", HistGradientBoostingRegressor()),
    ]
)

grid = hyperparams(met_pipe)
grid.fit(X_train, y_train)
y_pred = grid.predict(X_test)

RMSE, MAE, R2 = model_evaluation(grid, X_test, y_test)
print(f"Test RMSE: {RMSE:,.2f}")
print(f"Test MAE : {MAE:,.2f}")
print(f"Test R²  : {R2:.4f}")

# Visualization of predicted vs Actual data
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.3, s=15)

# predicted = actual line
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val],
         color="red", linestyle="--", linewidth=2)

plt.xlabel("Actual House Value ($)")
plt.ylabel("Predicted House Value ($)")
plt.title(f"Actual vs. Predicted (R² = {R2:.3f})")
plt.grid(True)

# 5. Show the plot window
plt.show()
