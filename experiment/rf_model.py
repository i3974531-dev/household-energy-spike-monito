# from sklearn.ensemble import RandomForestRegressor
# from Data.inspect_data import X_train, y_train, validation

# rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
# rf_model.fit(X_train, y_train)

# if __name__ == "__main__":
            
#             first_row = validation.iloc[[0]]
#             prediction = rf_model.predict(first_row[features])[0]
#             actual = first_row["Appliances"].iloc[0]

#             print("RF expected:", round(prediction, 2), "Wh | Actual:", actual, "Wh")


#             rf_expected = rf_model.predict(validation[features])
#             rf_gap = validation["Appliances"] - rf_expected
#             rf_alerts = rf_gap > 100
#             rf_expected_validation_gap = rf_gap

            
#             print("RF validation alerts:", rf_alerts.sum(), "/", len(validation))\

#             sample = validation.sample(n=20, random_state=42)
#             spiked_usage = sample["Appliances"] + 150

#             rf_expected = rf_model.predict(sample[features])
#             rf_gap = spiked_usage - rf_expected
#             rf_caught = (rf_gap > 100).sum()

#             print("Random Forest caught:", rf_caught, "/", len(sample))
#             print("RF spikes caught at 150 Wh:", (rf_gap > 150).sum(), "/", len(sample))
#             print("RF original readings flagged at 150 Wh:", (rf_expected_validation_gap > 150).sum(), "/", len(validation))






from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
# from Data.inspect_data import X_train, y_train, validation
from Data.inspect_data import X_train, y_train, validation, features


# Hyperparameter tuning
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 5, 10, 20]
}

tscv = TimeSeriesSplit(n_splits=3)

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=tscv,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

# Select best Random Forest model
rf_model = grid_search.best_estimator_


if __name__ == "__main__":

    print("\nBest Parameters:", grid_search.best_params_)
    print("Best CV MAE:", round(-grid_search.best_score_, 2))

    # First reading prediction
    first_row = validation.iloc[[0]]
    prediction = rf_model.predict(first_row[features])[0]
    actual = first_row["Appliances"].iloc[0]

    print("RF expected:", round(prediction, 2), "Wh | Actual:", actual, "Wh")

    # Validation evaluation
    rf_expected = rf_model.predict(validation[features])
    rf_gap = validation["Appliances"] - rf_expected
    rf_alerts = rf_gap > 100
    rf_expected_validation_gap = rf_gap

    print("RF validation alerts:", rf_alerts.sum(), "/", len(validation))

    # Inject artificial spikes
    sample = validation.sample(n=20, random_state=42)
    spiked_usage = sample["Appliances"] + 150

    rf_expected = rf_model.predict(sample[features])
    rf_gap = spiked_usage - rf_expected

    # Threshold 100 Wh
    rf_caught = (rf_gap > 100).sum()

    print("Random Forest caught:", rf_caught, "/", len(sample))

    # Threshold 150 Wh
    print("RF spikes caught at 150 Wh:",
          (rf_gap > 150).sum(), "/", len(sample))

    print("RF original readings flagged at 150 Wh:",
          (rf_expected_validation_gap > 150).sum(), "/", len(validation))