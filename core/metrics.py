"""Scores in Wh, beside simple baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import config
from core.data import TARGET
from core.forecast import STEPS_PER_WEEK, own_forecast, real_lag_forecast, week_starts


def score(actual, predicted) -> dict[str, float]:
    return {"R2": float(r2_score(actual, predicted)),
            "RMSE": float(mean_squared_error(actual, predicted) ** 0.5),
            "MAE": float(mean_absolute_error(actual, predicted))}


def score_table(model, readings: pd.DataFrame) -> list[dict]:
    usage = readings[TARGET].to_numpy(float)
    first = int(np.flatnonzero(readings["date"] >= config.TEST_START)[0])
    n = len(readings) - first
    rows = [
        {"name": "Next-10-minute prediction", "period": "next 10 min, full test period",
         **score(usage[first:], real_lag_forecast(model, readings, first, n))},
        {"name": "Same as last reading", "period": "next 10 min, full test period",
         **score(usage[first:], usage[first - 1:-1])},
    ]
    weeks = week_starts(readings)[::7]  # weeks that do not overlap
    own = [score(usage[s:s + STEPS_PER_WEEK], own_forecast(model, readings, s, STEPS_PER_WEEK)) for s in weeks]
    last = [score(usage[s:s + STEPS_PER_WEEK], usage[s - STEPS_PER_WEEK:s]) for s in weeks]
    for name, results in (("What-if forecast", own), ("Same time last week", last)):
        rows.append({"name": name, "period": f"whole week, average of {len(weeks)} weeks",
                     **{k: float(np.mean([r[k] for r in results])) for k in ("R2", "RMSE", "MAE")}})
    return rows
