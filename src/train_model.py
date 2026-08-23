"""
train_model.py
---------------
Trains and compares three regression models (Linear Regression,
Decision Tree, Random Forest), runs cross-validation and
hyperparameter tuning on Random Forest, and selects the best model.
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def get_base_models():
    """Instantiate the three baseline regression models."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42
        ),
    }


def evaluate_predictions(y_true, y_pred):
    """Compute MAE, RMSE, and R2 for a set of predictions."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Train each baseline model and evaluate it on the test set.

    Returns
    -------
    trained_models : dict[str, estimator]
    results : dict[str, dict]  (metrics per model)
    predictions : dict[str, np.ndarray]  (test-set predictions per model)
    """
    models = get_base_models()
    trained_models = {}
    results = {}
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        trained_models[name] = model
        results[name] = evaluate_predictions(y_test, y_pred)
        predictions[name] = y_pred

        print(
            f"[train_model] {name}: "
            f"MAE={results[name]['MAE']:.2f}, "
            f"RMSE={results[name]['RMSE']:.2f}, "
            f"R2={results[name]['R2']:.4f}"
        )

    return trained_models, results, predictions


def run_cross_validation(model, X, y, cv=5):
    """Run k-fold cross-validation and return the average MAE.

    Why cross-validation is useful:
    A single train/test split can be lucky or unlucky depending on
    which rows land in the test set. Cross-validation repeatedly
    trains and evaluates the model on different folds of the data,
    giving a more robust, less noisy estimate of how well the model
    is likely to generalize to new, unseen data.
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    mae_scores = -scores
    avg_mae = mae_scores.mean()
    print(f"[train_model] {cv}-fold CV MAE scores: {np.round(mae_scores, 2)}")
    print(f"[train_model] Average CV MAE: {avg_mae:.2f}")
    return avg_mae, mae_scores


def tune_random_forest(X_train, y_train, cv=5):
    """Run GridSearchCV to tune RandomForestRegressor hyperparameters."""
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [5, 10, 15],
        "min_samples_split": [2, 5],
    }

    base_rf = RandomForestRegressor(random_state=42)

    grid_search = GridSearchCV(
        estimator=base_rf,
        param_grid=param_grid,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    print(f"[train_model] Best parameters found: {grid_search.best_params_}")
    print(f"[train_model] Best CV MAE: {-grid_search.best_score_:.2f}")

    return grid_search.best_estimator_, grid_search.best_params_


def select_best_model(results: dict):
    """Select the best model based on lowest MAE, then RMSE, then highest R2.

    We rank primarily on MAE (most interpretable, in minutes),
    breaking ties with RMSE (penalizes larger errors more) and R2
    (proportion of variance explained) as secondary criteria.
    """
    ranked = sorted(
        results.items(),
        key=lambda item: (item[1]["MAE"], item[1]["RMSE"], -item[1]["R2"]),
    )
    best_name = ranked[0][0]
    print(f"[train_model] Best Model: {best_name}")
    return best_name
