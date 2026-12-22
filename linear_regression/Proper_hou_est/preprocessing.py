# in the previous project we tried predicting housing prices from scratch which was bemeficial for learning how regression works
# However the model we created was incredibly inaccurate so now in this we shall use skikit learn and perform some
# preprocessing steps for a more accurate model

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (OneHotEncoder, StandardScaler)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
# adding some custom cols


def add_cols(X: pd.DataFrame):
    X = X.copy()
    X["room_per_houses"] = X["total_rooms"] / X["households"].replace(
        0, np.nan
    )
    X["bedrooms_per_room"] = X["total_bedrooms"] / X["total_rooms"].replace(
        0, np.nan
    )
    X["population_per_household"] = X["population"] / X["households"].replace(
        0, np.nan
    )
    return X
# preprocessor function


def prep_data(
    num_cols: list[str],
    cat_cols: list[str] | None = None,
    scaler: str = "standard",
) -> ColumnTransformer:

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median").set_output(
                transform="pandas")),  # repace missing data by their median
            # add the custom cols
            ("add_cols", FunctionTransformer(add_cols, validate=False)),
            ("post_imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

    # in scikit-learn, a Pipeline counts as a single transformer because it has .fit() and .transform()
    transformers = [("nums", num_pipe, num_cols)]
    # deal with categorical cols
    if (cat_cols):
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
            ]
        )
        transformers.append(("cats", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")
