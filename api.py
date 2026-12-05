from typing import Literal
from functools import lru_cache

import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve, roc_auc_score
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from Data.inspect_data import features, test, validation
from results.model import model


app = FastAPI(title="Household Energy Spike Monitor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SPIKE_SIZE_WH = 150
SAMPLE_SIZE = 200


@lru_cache(maxsize=2)
def evaluation_data(dataset):

    data = test if dataset == "test" else validation

    expected = {
        "baseline": data["expected"],
        "lr": pd.Series(
            model.predict(data[features]),
            index=data.index
        )
    }

    indices = data.sample(
        n=SAMPLE_SIZE,
        random_state=42
    ).index

    sizes = np.random.default_rng(42).choice(
        [50, 100, 150, 200, 250],
        size=SAMPLE_SIZE
    )

    gaps = {
        k: data["Appliances"] - v
        for k, v in expected.items()
    }

    return data, expected, indices, sizes, gaps


@app.get("/readings")
def get_readings(
    method: Literal["baseline", "lr"] = "lr",
    threshold_wh: float = Query(default=100, ge=0)
):

    data, expected, indices, sizes, gaps = evaluation_data("test")

    unchanged = ~data.index.isin(indices)

    comparison = {}

    for k, gap in gaps.items():

        caught = int(
            (gap.loc[indices] + SPIKE_SIZE_WH > threshold_wh).sum()
        )

        comparison[k] = {
            "spikes_caught": caught,
            "spikes_missed": SAMPLE_SIZE - caught,
            "false_alarms": int(
                ((gap > threshold_wh) & unchanged).sum()
            ),
            "unchanged_readings": int(unchanged.sum())
        }

    readings = data[["date", "Appliances"]].copy()

    readings = readings.rename(
        columns={"Appliances": "actual_wh"}
    )

    readings["expected_wh"] = expected[method]
    readings["gap_wh"] = gaps[method]
    readings["alert"] = gaps[method] > threshold_wh

    return {
        "method": method,
        "threshold_wh": threshold_wh,
        "total_readings": len(readings),
        "flagged_readings": int(readings["alert"].sum()),
        "comparison": comparison,
        "readings": readings.to_dict(orient="records")
    }


# ROC curve and AUC
@lru_cache(maxsize=2)
def roc_results(dataset):

    data, _, indices, _, gaps = evaluation_data(dataset)

    labels = np.concatenate([
        np.zeros(len(data)),
        np.ones(SAMPLE_SIZE)
    ])

    result = {}

    for k, gap in gaps.items():

        scores = np.concatenate([
            gap.to_numpy(),
            gap.loc[indices].to_numpy() + SPIKE_SIZE_WH
        ])

        fpr, tpr, _ = roc_curve(labels, scores)

        result[k] = {
            "auc": float(roc_auc_score(labels, scores)),
            "points": [
                {
                    "x": float(x),
                    "y": float(y)
                }
                for x, y in zip(fpr, tpr)
            ]
        }

    return result


# ROC and gap-aware evaluation endpoint
@app.get("/evaluation")
def get_evaluation(
    dataset: Literal["validation", "test"] = "test",
    threshold_wh: float = Query(default=100, ge=0)
):

    data, _, indices, sizes, gaps = evaluation_data(dataset)

    thresholds = list(range(25, 201, 5))

    methods = {}

    for k, gap in gaps.items():

        fixed = gap.loc[indices].to_numpy() + SPIKE_SIZE_WH

        variable = gap.loc[indices].to_numpy() + sizes

        def metrics(t):

            caught = int((fixed > t).sum())
            flagged = int((gap > t).sum())

            weighted_recall = (
                100 * sizes[variable > t].sum() / sizes.sum()
            )

            return {
                "threshold": t,
                "caught": caught,
                "missed": SAMPLE_SIZE - caught,
                "detection_rate": 100 * caught / SAMPLE_SIZE,
                "original_alerts": flagged,
                "original_flag_rate": 100 * flagged / len(data),
                "weighted_recall": float(weighted_recall)
            }

        methods[k] = {
            **roc_results(dataset)[k],
            "current": metrics(threshold_wh),
            "sweep": [
                metrics(t) for t in thresholds
            ]
        }

    return {
        "dataset": dataset,
        "total_readings": len(data),
        "sample_size": SAMPLE_SIZE,
        "methods": methods
    }
from pathlib import Path
from fastapi.responses import FileResponse


@app.get("/", response_class=FileResponse)
def dashboard():
    return FileResponse(Path(__file__).resolve().parent / "frontend" / "index.html")
