"""Numbers behind the screens."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

import config
from core.controls import shift_environment
from core.data import TARGET, load_readings
from core.features import environment_values
from core.forecast import STEPS_PER_WEEK, effect_curves, own_forecast, real_lag_forecast, week_starts
from core.metrics import score_table
from core.training import load_or_train
from models import get_model

READINGS = load_readings(config.DATA_PATH)
BUNDLE = load_or_train(get_model(config.ACTIVE_MODEL), READINGS)
MODEL, RANGES = BUNDLE["model"], BUNDLE["ranges"]
WEEKS = week_starts(READINGS)
SCORES = score_table(MODEL, READINGS)
KEYS = list(MODEL.controls)


def clean(offsets: dict) -> dict:
    """An empty number box counts as no change."""
    return {k: v or 0 for k, v in offsets.items()}


def freeze(offsets: dict) -> tuple:
    return tuple(sorted((k, float(v)) for k, v in offsets.items()))


@lru_cache(maxsize=64)
def next_prediction(week: int):
    return real_lag_forecast(MODEL, READINGS, week, STEPS_PER_WEEK)


@lru_cache(maxsize=256)
def what_if(week: int, frozen: tuple = ()):
    return own_forecast(MODEL, READINGS, week, STEPS_PER_WEEK, dict(frozen))


@lru_cache(maxsize=64)
def curves(week: int, frozen: tuple):
    return effect_curves(MODEL, READINGS, week, dict(frozen), points=5)


def week_lines(week: int, offsets: dict) -> dict:
    actual = READINGS[TARGET].to_numpy(float)[week:week + STEPS_PER_WEEK]
    zero = freeze({k: 0 for k in KEYS})
    return {"actual": actual, "next": next_prediction(week), "before": what_if(week, zero),
            "after": what_if(week, freeze(offsets))}


def week_conditions(week: int, offsets: dict) -> dict:
    """The conditions the model uses for each prediction: those from 10 minutes before."""
    window = READINGS.iloc[week - 1:week + STEPS_PER_WEEK - 1]
    values = environment_values(shift_environment(window, offsets))
    return {k: values[k] for k in KEYS}


def conditions(week: int, offsets: dict) -> dict[str, list[float]]:
    return {k: v.round(2).tolist() for k, v in week_conditions(week, offsets).items()}


def outside_shares(week: int, offsets: dict) -> dict[str, float]:
    """Share of the week, per input, that is outside the values seen in training."""
    return {k: float(((v < RANGES[k][0]) | (v > RANGES[k][1])).mean()) for k, v in week_conditions(week, offsets).items()}


def moment(week: int, step: int) -> pd.Timestamp:
    return READINGS["date"].iloc[week + step]


def week_dates(week: int) -> list[str]:
    return READINGS["date"].iloc[week:week + STEPS_PER_WEEK].dt.strftime("%Y-%m-%dT%H:%M:%S").to_list()


def effect_range(lines: dict) -> list[float]:
    """A fixed top keeps the scale still while a slider moves. The houses use it too."""
    return [0, float(max(1.6 * lines["before"].max(), 1.05 * lines["after"].max()))]


def usual_day() -> pd.DataFrame:
    """Average usage for each hour of the day, from training readings only."""
    train = READINGS[READINGS["date"] < config.TEST_START]
    kind = (train["date"].dt.day_of_week >= 5).map({False: "Weekday", True: "Weekend"}).rename("kind")
    return train.groupby([train["date"].dt.hour.rename("hour"), kind])[TARGET].mean().unstack()
