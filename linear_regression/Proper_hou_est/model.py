import pandas as pd
from Proper_hou_est.preprocessing import prep_data

df = pd.read_csv("tests/Housing Dataset.csv")
feature_cols = [
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]

X = df[feature_cols]  # keep as DataFrame so column names stay intact
y = df["median_house_value"]

prep = prep_data(num_cols=feature_cols, cat_cols=[], scaler="standard")
print(prep)  # shows the pipeline structure

# To actually run it and see the preprocessed numbers:
X_prepared = prep.fit_transform(X)
print(X_prepared.shape)  # should be (rows, 9) -> 6 original + 3 ratio cols
print(X_prepared[:5])
