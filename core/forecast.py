"""The two ways the app uses the model.

real_lag_forecast   next-10-minute prediction: every prediction uses real past readings
own_forecast        what-if forecast: each prediction becomes a past reading for the next one
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from core import features as F
from core.controls import CONTROLS, shift_environment
from core.data import TARGET

STEPS_PER_DAY = 144
STEPS_PER_WEEK = 7 * STEPS_PER_DAY
# exp() overflows for very large values, so a runaway forecast is capped (about 22,000 Wh).
MAX_LOG = 10.0


def real_lag_forecast(model, readings: pd.DataFrame, start: int, steps: int) -> np.ndarray:
    frame = F.build_frame(readings.iloc[start - F.HISTORY:start + steps])
    return np.exp(model.predict(frame[model.features].to_numpy(float)))


def own_forecasts(model, readings: pd.DataFrame, start: int, steps: int, scenarios: list[dict]) -> np.ndarray:
    """Run many slider scenarios together. Returns Wh with shape (scenarios, steps)."""
    if start < F.HISTORY:
        raise ValueError("A forecast needs 24 hours of readings before it")
    # One extra row at the front: the environment comes from 10 minutes before each step.
    window = readings.iloc[start - 1:start + steps]
    known = [F.known_features(shift_environment(window, offsets)) for offsets in scenarios]
    fixed = {name: np.stack([k[name] for k in known]) for name in known[0]}

    n = len(scenarios)
    usage = np.empty((n, F.HISTORY + steps))
    usage[:, :F.HISTORY] = np.log(readings[TARGET].to_numpy(float)[start - F.HISTORY:start])
    X = np.empty((n, steps, len(model.features)))
    usage_columns = []
    for j, name in enumerate(model.features):
        if name in fixed:
            X[:, :, j] = fixed[name]
        else:
            usage_columns.append((j, name))

    for i in range(steps):
        past = F.usage_features(usage[:, i:i + F.HISTORY])
        for j, name in usage_columns:
            X[:, i, j] = past[name]
        usage[:, F.HISTORY + i] = np.minimum(model.predict(X[:, i]), MAX_LOG)
    return np.exp(usage[:, F.HISTORY:])


def own_forecast(model, readings, start: int, steps: int, offsets: dict | None = None) -> np.ndarray:
    return own_forecasts(model, readings, start, steps, [offsets or {}])[0]


def effect_curves(model, readings, start: int, offsets: dict, points: int = 9) -> dict:
    """Week-average Wh over each slider's range, with the other sliders kept where they are."""
    grids = {c: np.linspace(-CONTROLS[c].span, CONTROLS[c].span, points) for c in model.controls}
    scenarios = [{**offsets, c: float(value)} for c, grid in grids.items() for value in grid]
    if not scenarios:
        return {}
    means = own_forecasts(model, readings, start, STEPS_PER_WEEK, scenarios).mean(axis=1)
    return {c: (grid, means[i * points:(i + 1) * points]) for i, (c, grid) in enumerate(grids.items())}


def week_starts(readings: pd.DataFrame) -> list[int]:
    """Row numbers of every midnight in the test period that has a full week after it."""
    dates = readings["date"]
    midnight = (dates.dt.hour * 60 + dates.dt.minute == 0) & (dates >= config.TEST_START)
    return [int(i) for i in np.flatnonzero(midnight) if i + STEPS_PER_WEEK <= len(readings)]
