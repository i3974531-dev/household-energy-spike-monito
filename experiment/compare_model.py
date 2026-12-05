import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from Data.inspect_data import (
    X_train, y_train, validation, features
)


# 1. Train all models

lr = LinearRegression()
lr.fit(X_train, y_train)


rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=5,
    min_samples_leaf=5,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)


xgb = XGBRegressor(
    learning_rate=0.1,
    max_depth=3,
    min_child_weight=1,
    n_estimators=50,
    objective="reg:squarederror",
    random_state=42
)

xgb.fit(X_train, y_train)

print("All models trained successfully")


# 2. Calculate expected usage

expected = {
    "Baseline": validation["expected"],
    "Linear Regression": lr.predict(validation[features]),
    "Random Forest": rf.predict(validation[features]),
    "XGBoost": xgb.predict(validation[features])
}


# 3. Select 200 random readings

sample = validation.sample(n=200, random_state=42)

spike_size = 150

spiked_usage = sample["Appliances"] + spike_size


# 4. Define thresholds

thresholds = [50, 75, 100, 125, 150]

results = []


# 5. Evaluate all models

for name, prediction in expected.items():

    prediction = pd.Series(
        prediction,
        index=validation.index
    )

    original_gap = validation["Appliances"] - prediction

    spike_gap = spiked_usage - prediction.loc[sample.index]

    for threshold in thresholds:

        caught = (spike_gap > threshold).sum()

        missed = len(sample) - caught

        alerts = (original_gap > threshold).sum()

        detection_rate = caught / len(sample) * 100

        alert_rate = alerts / len(validation) * 100

        results.append({
            "Model": name,
            "Threshold": threshold,
            "Caught": caught,
            "Missed": missed,
            "Detection %": round(detection_rate, 2),
            "Alerts": alerts,
            "Alert %": round(alert_rate, 2)
        })


# 6. Display final results

results_df = pd.DataFrame(results)

for threshold in thresholds:

    print(f"\n===== Threshold: {threshold} Wh =====\n")

    print(
        results_df[
            results_df["Threshold"] == threshold
        ].to_string(index=False)
    )


# 7. Save results

results_df.to_csv("model_comparison.csv", index=False)

print("\nResults saved in model_comparison.csv")