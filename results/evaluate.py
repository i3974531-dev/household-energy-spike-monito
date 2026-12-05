# from results.model import model
# # from Data.inspect_data import validation
# from Data.inspect_data import X_train, y_train, validation, features


# first_row = validation.iloc[[0]]
# prediction = model.predict(first_row[features])[0]
# print("Expected:", round(prediction, 2), "Wh | Actual:", first_row["Appliances"].iloc[0], "Wh")

# from Data.inspect_data import threshold
# gap = first_row["Appliances"].iloc[0] - prediction
# alert = gap > threshold
# print("Gap:", round(gap, 2), "Wh | Alert:", alert)


# val_expected = model.predict(validation[features])
# val_gap = validation["Appliances"] - val_expected
# val_alert = val_gap > threshold
# print("Flagged validation readings:", val_alert.sum(), "/", len(validation))

# baseline_alert = validation["gap"] > threshold
# print("Baseline alerts:", baseline_alert.sum())
# print("Linear Regression alerts:", val_alert.sum())

# spiked_usage = first_row["Appliances"].iloc[0] + 150
# spiked_gap = spiked_usage - prediction
# print("Spike ke baad gap:", round(spiked_gap, 2), "Wh")
# print("Spike detected:", spiked_gap > threshold)


# baseline_expected = first_row["expected"].iloc[0]
# baseline_spiked_gap = spiked_usage - baseline_expected
# print("Baseline gap:", round(baseline_spiked_gap, 2), "Wh")
# print("Baseline spike detected:", baseline_spiked_gap > threshold)


# sample = validation.sample(n=200, random_state=42)
# spiked_usage = sample["Appliances"] + 150
# print("Baseline caught:", ((spiked_usage - sample["expected"]) > threshold).sum(), "/ 200")
# print("Linear Regression caught:", ((spiked_usage - model.predict(sample[features])) > threshold).sum(), "/ 20")

# new_threshold = 150
# sample_gap = spiked_usage - model.predict(sample[features])
# print("Spikes caught at 150 Wh:", (sample_gap > new_threshold).sum(), "/ 200")
# print("Original readings flagged at 150 Wh:", (val_gap > new_threshold).sum(), "/", len(val_gap))


# baseline_sample_gap = spiked_usage - sample["expected"]
# print("Baseline spikes caught at 150 Wh:", (baseline_sample_gap > new_threshold).sum(), "/ 200")
# print("Baseline original readings flagged at 150 Wh:", (validation["gap"] > new_threshold).sum(), "/", len(validation))


# from Data.inspect_data import test
# test_threshold = 100
# test_lr_gap = test["Appliances"] - model.predict(test[features])
# print("Test baseline alerts:", (test["gap"] > test_threshold).sum(), "/", len(test))
# print("Test Linear Regression alerts:", (test_lr_gap > test_threshold).sum(), "/", len(test))

# test_sample = test.sample(n=200, random_state=42)
# baseline_spike_gap = test_sample["gap"] + 150
# lr_spike_gap = test_lr_gap.loc[test_sample.index] + 150
# print("Test baseline spikes caught:", (baseline_spike_gap > test_threshold).sum(), "/ 200")
# print("Test Linear Regression spikes caught:", (lr_spike_gap > test_threshold).sum(), "/ 200")

# def get_alerts(gaps, threshold_wh):
#     return gaps > threshold_wh

# lr_alerts = get_alerts(test_lr_gap, 100)
# print("Test Linear Regression alerts:", lr_alerts.sum())


# results = test[["date", "Appliances"]].copy()
# results["baseline_expected"] = test["expected"]
# results["lr_expected"] = model.predict(test[features])
# print(results.head(3).to_string(index=False))





from results.model import model
from Data.inspect_data import validation, test, features

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score
from pathlib import Path


SPIKE_SIZE = 150
SAMPLE_SIZE = 200
THRESHOLDS = [50, 75, 100, 125, 150]

OUTPUT_DIR = Path(__file__).resolve().parent


def get_alerts(gaps, threshold_wh):
    return gaps > threshold_wh


# ROC curve and AUC score
def plot_roc(baseline_gap, lr_gap,
             baseline_spike_gap, lr_spike_gap,
             dataset_name):

    y_true = np.concatenate([
        np.zeros(len(baseline_gap)),
        np.ones(len(baseline_spike_gap))
    ])

    baseline_scores = np.concatenate([
        baseline_gap,
        baseline_spike_gap
    ])

    lr_scores = np.concatenate([
        lr_gap,
        lr_spike_gap
    ])

    baseline_fpr, baseline_tpr, _ = roc_curve(
        y_true, baseline_scores
    )

    lr_fpr, lr_tpr, _ = roc_curve(
        y_true, lr_scores
    )

    baseline_auc = roc_auc_score(
        y_true, baseline_scores
    )

    lr_auc = roc_auc_score(
        y_true, lr_scores
    )

    print("\n========== ROC-AUC ==========")
    print("Baseline AUC:", round(baseline_auc, 4))
    print("Linear Regression AUC:", round(lr_auc, 4))

    plt.figure(figsize=(8, 6))

    plt.plot(
        baseline_fpr,
        baseline_tpr,
        label=f"Baseline (AUC = {baseline_auc:.4f})",
        linewidth=2
    )

    plt.plot(
        lr_fpr,
        lr_tpr,
        label=f"Linear Regression (AUC = {lr_auc:.4f})",
        linewidth=2
    )

    plt.plot([0, 1], [0, 1], "--", color="gray")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {dataset_name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = dataset_name.lower().replace(" ", "_")
    path = OUTPUT_DIR / f"roc_{filename}.png"

    plt.savefig(path, dpi=300)
    plt.close()

    print("ROC plot saved:", path)


# Gap-aware metric
def gap_aware_recall(gaps, spike_sizes, threshold_wh):

    detected = np.asarray(
        get_alerts(gaps, threshold_wh)
    )

    detected_energy = spike_sizes[detected].sum()
    total_energy = spike_sizes.sum()

    return detected_energy / total_energy * 100


def evaluate(data, dataset_name):

    # Calculate expected usage
    lr_expected = model.predict(data[features])
    baseline_expected = data["expected"]

    # Calculate original gaps
    lr_gap = data["Appliances"] - lr_expected
    baseline_gap = data["Appliances"] - baseline_expected

    # Select readings for spike injection
    sample = data.sample(
        n=SAMPLE_SIZE,
        random_state=42
    )

    # Fixed-size spike injection
    lr_spike_gap = lr_gap.loc[sample.index] + SPIKE_SIZE

    baseline_spike_gap = (
        baseline_gap.loc[sample.index] + SPIKE_SIZE
    )

    print(f"\n========== {dataset_name} ==========")
    print("Total readings:", len(data))
    print("Injected spikes:", len(sample))

    # Original threshold evaluation
    for t in THRESHOLDS:

        print(f"\nThreshold: {t} Wh")

        baseline_caught = get_alerts(
            baseline_spike_gap, t
        ).sum()

        lr_caught = get_alerts(
            lr_spike_gap, t
        ).sum()

        baseline_alerts = get_alerts(
            baseline_gap, t
        ).sum()

        lr_alerts = get_alerts(
            lr_gap, t
        ).sum()

        print("Baseline caught:",
              baseline_caught, "/", len(sample))

        print("Linear Regression caught:",
              lr_caught, "/", len(sample))

        print("Baseline detection rate:",
              round(baseline_caught / len(sample) * 100, 2), "%")

        print("LR detection rate:",
              round(lr_caught / len(sample) * 100, 2), "%")

        print("Baseline alerts:",
              baseline_alerts, "/", len(data))

        print("LR alerts:",
              lr_alerts, "/", len(data))

    # Generate ROC curve
    plot_roc(
        baseline_gap,
        lr_gap,
        baseline_spike_gap,
        lr_spike_gap,
        dataset_name
    )

    # Variable-size spike injection
    rng = np.random.default_rng(42)

    spike_sizes = rng.choice(
        [50, 100, 150, 200, 250],
        size=len(sample)
    )

    baseline_variable_gap = (
        baseline_gap.loc[sample.index] + spike_sizes
    )

    lr_variable_gap = (
        lr_gap.loc[sample.index] + spike_sizes
    )

    print("\n========== GAP-AWARE EVALUATION ==========")

    for t in THRESHOLDS:

        baseline_weighted = gap_aware_recall(
            baseline_variable_gap,
            spike_sizes,
            t
        )

        lr_weighted = gap_aware_recall(
            lr_variable_gap,
            spike_sizes,
            t
        )

        print(f"\nThreshold: {t} Wh")

        print("Baseline weighted recall:",
              round(baseline_weighted, 2), "%")

        print("LR weighted recall:",
              round(lr_weighted, 2), "%")


if __name__ == "__main__":

    evaluate(validation, "VALIDATION DATASET")
    evaluate(test, "TEST DATASET")