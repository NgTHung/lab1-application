"""Feature code shared by training and prediction.

The row for time t only uses information from before t, plus the calendar of t:

* usage_features     past usage (lags, the same time yesterday, last hour)
* calendar_features  time of day and day of week
* environment        temperature, humidity and wind from 10 minutes before t

To add a feature for a new model, add it to `known_features` (environment or
calendar) or `usage_features` (past usage). Models list the columns they want.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.controls import CONTROLS, INDOOR_ROOMS
from core.data import TARGET

HISTORY = 144     # past readings needed for one prediction: 24 h of 10-minute steps
N_LAGS = 9        # same as Lab1
HOUR_STEPS = 6    # 10-minute steps in one hour

USAGE = [f"lag{k}" for k in range(1, N_LAGS + 1)] + ["lag_day", "roll_mean_1h", "roll_std_1h", "roll_max_1h"]
CALENDAR = [f"hour_{f}{k}" for k in (1, 2, 3) for f in ("sin", "cos")] + ["is_weekend", "dow_sin", "dow_cos"]
ENVIRONMENT = ["T_in", "RH_in", "T_out", "RH_out", "Windspeed"]
ALL = USAGE + CALENDAR + ENVIRONMENT

LABELS = {
    "lag1": "Last reading", "lag_day": "Same time yesterday", "roll_mean_1h": "Average of the last hour",
    "roll_std_1h": "Spread of the last hour", "roll_max_1h": "Highest of the last hour", "is_weekend": "Weekend",
    "dow_sin": "Day of week (sine)", "dow_cos": "Day of week (cosine)",
    **{f"lag{k}": f"Reading {10 * k} min ago" for k in range(2, N_LAGS + 1)},
    **{f"hour_{f}{k}": f"Time of day ({'sine' if f == 'sin' else 'cosine'} {k})" for k in (1, 2, 3) for f in ("sin", "cos")},
    **{name: control.label for name, control in CONTROLS.items()},
}


def feature_label(name: str) -> str:
    """The name people see. Unknown features keep their own name."""
    return LABELS.get(name, name)


def usage_features(windows: np.ndarray) -> dict[str, np.ndarray]:
    """Features from log usage. Each row of `windows` is HISTORY values, oldest first."""
    out = {f"lag{k}": windows[:, -k] for k in range(1, N_LAGS + 1)}
    out["lag_day"] = windows[:, -HISTORY]
    last_hour = windows[:, -HOUR_STEPS:]
    # Written with basic operations because the forecast calls this 1,008 times per week.
    mean = np.add.reduce(last_hour, axis=1) / HOUR_STEPS
    gap = last_hour - mean[:, None]
    out["roll_mean_1h"] = mean
    out["roll_std_1h"] = np.sqrt(np.add.reduce(gap * gap, axis=1) / (HOUR_STEPS - 1))
    out["roll_max_1h"] = np.maximum.reduce(last_hour, axis=1)
    return out


def calendar_features(dates: pd.Series) -> dict[str, np.ndarray]:
    out = {}
    day_part = ((dates.dt.hour * 60 + dates.dt.minute) / (24 * 60)).to_numpy()
    for k in (1, 2, 3):
        out[f"hour_sin{k}"] = np.sin(2 * np.pi * k * day_part)
        out[f"hour_cos{k}"] = np.cos(2 * np.pi * k * day_part)
    weekday = dates.dt.day_of_week.to_numpy()
    out["is_weekend"] = (weekday >= 5).astype(float)
    out["dow_sin"] = np.sin(2 * np.pi * weekday / 7)
    out["dow_cos"] = np.cos(2 * np.pi * weekday / 7)
    return out


def environment_values(readings: pd.DataFrame) -> dict[str, np.ndarray]:
    """House-level environment at the time of each reading (not shifted)."""
    return {
        "T_in": readings[[f"T{i}" for i in INDOOR_ROOMS]].mean(axis=1).to_numpy(float),
        "RH_in": readings[[f"RH_{i}" for i in INDOOR_ROOMS]].mean(axis=1).to_numpy(float),
        "T_out": readings["T_out"].to_numpy(float),
        "RH_out": readings["RH_out"].to_numpy(float),
        "Windspeed": readings["Windspeed"].to_numpy(float),
    }


def known_features(readings: pd.DataFrame) -> dict[str, np.ndarray]:
    """Features that do not depend on past usage, for every reading except the first."""
    out = calendar_features(readings["date"].iloc[1:])
    out.update({name: values[:-1] for name, values in environment_values(readings).items()})
    return out


def build_frame(readings: pd.DataFrame) -> pd.DataFrame:
    """All features plus the target. The first HISTORY rows have no full history, so they are dropped."""
    log_usage = np.log(readings[TARGET].to_numpy(float))
    windows = np.lib.stride_tricks.sliding_window_view(log_usage, HISTORY)[:-1]
    columns = {"date": readings["date"].to_numpy()[HISTORY:],
               TARGET: readings[TARGET].to_numpy(float)[HISTORY:],
               "log_target": log_usage[HISTORY:]}
    columns.update(usage_features(windows))
    columns.update({name: values[HISTORY - 1:] for name, values in known_features(readings).items()})
    return pd.DataFrame(columns)
