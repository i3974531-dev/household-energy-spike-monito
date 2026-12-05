# Household Energy Spike Monitor

**Udbhav’26 · IIT Guwahati Coding Club · AI/ML · Problem Statement 2**

The dashboard helps an energy analyst find ten-minute intervals when household appliances used more energy than expected. It plots measured and expected usage together, highlights flagged intervals, and lets the analyst adjust the alert threshold in watt-hours (Wh).

**At the default 100 Wh threshold, Linear Regression caught 190 of 200 injected test spikes and flagged 106 unchanged intervals.** On the same test window, the historical baseline caught 184 spikes and flagged 129 unchanged intervals. Linear Regression caught six more spikes while producing 23 fewer false alarms in this benchmark.

## Try the dashboard

1. Select **Linear Regression** and set the threshold to **100 Wh**.
2. Find a flagged interval on the timeline. Check its timestamp, measured usage, expected usage, and gap in the alerts table.
3. Switch to **Baseline** at the same threshold to see how the expected usage and alerts change.
4. Raise the threshold to **150 Wh** and inspect which alerts disappear.

## How a reading becomes an alert

Both methods estimate how much energy the appliances will use in the current ten-minute interval.

| Method | How it estimates expected usage |
| --- | --- |
| Historical baseline | Averages the previous six readings, covering one hour. |
| Linear Regression | Uses eight features: the previous three readings, the three- and six-reading rolling means, the six-reading rolling standard deviation, the hour, and the day of the week. |

The usage features are shifted by one reading before rolling statistics are calculated. This ensures that the estimate for each interval uses only earlier consumption readings and the known timestamp.

The dashboard calculates `gap_wh = actual_wh - expected_wh` and flags the interval when `gap_wh > threshold_wh`. For example, if the model expects 80 Wh and the meter records 210 Wh, the gap is 130 Wh. The interval triggers an alert at a 100 Wh threshold and clears at 150 Wh.

## Data and evaluation

The project uses the **UCI Appliances Energy Prediction** dataset (`energydata_complete.csv`). The target is household appliance energy consumption in Wh, recorded every ten minutes. The 19,735 readings are split in chronological order.

| Split | Readings | Purpose |
| --- | ---: | --- |
| Training | 13,814 | Fit the regression model. The first six readings lack a full hour of history, leaving 13,808 usable training rows. |
| Validation | 2,960 | Compare candidate models and measure how the threshold affects detection. |
| Test | 2,961 | Evaluate both dashboard methods on the same held-out window. |

[Dataset source — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)

### Why we selected Linear Regression

At 100 Wh, Linear Regression caught **196 of 200** injected validation spikes. Random Forest and XGBoost each caught **189 of 200**. In a separate pass over the 2,960 original validation readings, Linear Regression flagged 107 intervals, Random Forest flagged 96, and XGBoost flagged 98. We selected Linear Regression because catching seven additional spikes was worth the higher alert count for this dashboard.

### Held-out test results at 100 Wh

The benchmark adds **150 Wh** to each of **200 selected test readings**. A spike is caught when the modified reading exceeds its expected usage by more than 100 Wh. The false alarm rate is the share of the **2,761 unchanged test readings** that also trigger an alert.

| Method | Spikes caught | Spikes missed | Recall | Unchanged readings flagged | False alarm rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical baseline | 184 | 16 | 92.0% | 129 | 4.67% |
| Linear Regression | 190 | 10 | 95.0% | 106 | 3.84% |

### What happens when the threshold changes?

The table below uses the **validation window**. The *caught* columns count detections among 200 injected spikes. The *original alerts* columns count flags in a separate pass over all 2,960 original validation readings.

| Threshold | Baseline caught | Regression caught | Baseline original alerts | Regression original alerts |
| ---: | ---: | ---: | ---: | ---: |
| 50 Wh | 189 | 199 | 190 | 159 |
| 75 Wh | 185 | 199 | 160 | 128 |
| 100 Wh | 180 | 196 | 142 | 107 |
| 125 Wh | 168 | 177 | 124 | 93 |
| 150 Wh | 87 | 55 | 111 | 79 |

Raising the regression threshold from 75 to 100 Wh removed **21 original alerts** and cost **three spike detections**. At 150 Wh, the threshold equals the injected increase. Because the alert rule uses a strict `>`, adding 150 Wh to a reading that exactly matched its forecast produces a 150 Wh gap and no alert.

## Run locally

Use Python 3.12. Open two terminals in the repository root, the folder containing `api.py` and `requirements.txt`.

**Terminal 1 — install dependencies and start the API**

```bash
python -m pip install -r requirements.txt
python -m uvicorn api:app --reload --port 8000
```

**Terminal 2 — serve the dashboard**

```bash
python -m http.server 5500 --directory frontend
```

Keep both terminals running and open the [local dashboard](http://127.0.0.1:5500/index.html).

The backend also provides [interactive API documentation](http://127.0.0.1:8000/docs) and a [sample readings response for Linear Regression at 100 Wh](http://127.0.0.1:8000/readings?method=lr&threshold_wh=100). Each reading includes its timestamp, actual usage, expected usage, gap, and alert status.

To run the model evaluation separately, use this command from the repository root:

```bash
python -m results.evaluate
```

## Repository structure

```text
Udbhav/
├── api.py                 # FastAPI backend and /readings endpoint
├── requirements.txt       # Python dependencies
├── Data/
│   └── inspect_data.py    # Dataset loading, time-ordered splits, and feature preparation
├── results/
│   ├── model.py           # Trains the eight-feature Linear Regression model
│   └── evaluate.py        # Evaluates spike detection across thresholds
├── experiment/            # Random Forest and XGBoost experiments
├── frontend/
│   └── index.html         # Chart.js timeline, threshold control, and alerts table
└── README.md              # Project overview, results, and setup instructions
```

## Interpreting the results

The meter records combined appliance usage, so a flagged interval tells the analyst **when** to investigate. Ordinary high-use activities can also produce large gaps. The reported recall measures detection of **injected 150 Wh increases in this household**. The original readings have no labels confirming appliance faults.