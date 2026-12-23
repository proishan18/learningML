# we will perform gridsearch to find the proper hyperparameters
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from Proper_hou_est.preprocessing import prep_data


def hyperparams(pipe):
    params = {
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_iter": [200, 400],
        "model__max_leaf_nodes": [31, 63],
        "model__l2_regularization": [0.0, 0.1, 1.0],
    }
    grid = GridSearchCV(
        estimator=pipe,
        param_grid=params,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        refit="rmse",
        cv=5,
        n_jobs=-1,
        return_train_score=True,
    )
    return grid


def model_evaluation(grid, X_test, y_test):
    best_idx = grid.best_index_
    print("Train RMSE:", -grid.cv_results_["mean_train_rmse"][best_idx])
    print("Val RMSE  :", -grid.cv_results_["mean_test_rmse"][best_idx])
    print("Model best params:", grid.best_params_)

    # Model errors
    y_pred = grid.predict(X_test)
    RMSE = root_mean_squared_error(y_test, y_pred)
    MAE = mean_absolute_error(y_test, y_pred)
    R2 = r2_score(y_test, y_pred)

    return RMSE, MAE, R2
