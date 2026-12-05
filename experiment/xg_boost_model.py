from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
# from Data.inspect_data import X_train, y_train, validation

from Data.inspect_data import X_train, y_train, validation, features


# Hyperparameter tuning
param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [2, 3, 5],
    "learning_rate": [0.05, 0.1],
    "min_child_weight": [1, 10, 20]
}

tscv = TimeSeriesSplit(n_splits=3)

grid_search = GridSearchCV(
    estimator=XGBRegressor(
        random_state=42,
        objective="reg:squarederror",
        n_jobs=1
    ),
    param_grid=param_grid,
    cv=tscv,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

xgb_model = grid_search.best_estimator_


if __name__ == "__main__":

    print("Best Parameters:", grid_search.best_params_)
    print("Best CV MAE:", round(-grid_search.best_score_, 2))

    # First reading prediction
    first_row = validation.iloc[[0]]
    prediction = xgb_model.predict(first_row[features])[0]
    actual = first_row["Appliances"].iloc[0]

    print("XGB expected:", round(prediction, 2),
          "Wh | Actual:", actual, "Wh")

    # Validation evaluation
    xgb_expected = xgb_model.predict(validation[features])
    xgb_validation_gap = validation["Appliances"] - xgb_expected

    print("XGB validation alerts:",
          (xgb_validation_gap > 100).sum(), "/", len(validation))

    # Inject artificial spikes
    sample = validation.sample(n=20, random_state=42)
    spiked_usage = sample["Appliances"] + 150

    xgb_expected = xgb_model.predict(sample[features])
    xgb_gap = spiked_usage - xgb_expected

    print("XGBoost caught:",
          (xgb_gap > 100).sum(), "/", len(sample))

    print("XGB spikes caught at 150 Wh:",
          (xgb_gap > 150).sum(), "/", len(sample))

    print("XGB original readings flagged at 150 Wh:",
          (xgb_validation_gap > 150).sum(), "/", len(validation))