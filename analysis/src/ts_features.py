"""Time-series feature matrix for one-step-ahead (t+1) forecasting.

Row tau in the output holds the target log(Appliances) at time tau and only
features that are known at the end of interval tau-1:

* past consumption: lags 1..p, the 24 h lag, and multi-scale rolling statistics
  of the past (window ends at tau-1);
* sensors and weather measured at tau-1, and their 10/30-min changes at tau-1;
* calendar of tau (known in advance): Fourier hour terms, weekday, weekend,
  public holidays, optional month terms;
* a daily seasonal profile learned from the training period only.

Used by notebooks/03_time_series_analysis.ipynb.
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from . import features as F

TEST_START = pd.Timestamp("2016-04-23 17:50:00")  # same boundary as notebook 02
ROLL_WINDOWS = {"30min": 3, "1h": 6, "3h": 18, "6h": 36, "24h": 144}
ROLL_STATS = ("mean", "std", "min", "max", "skew")
EXOG_LEVELS = ["lights", "lights_on"] + F.AGGREGATES + F.KEY_ROOMS + F.OUTDOOR_REDUCED
EXOG_DELTAS = F.ACTIVITY  # dT{i}_1 and dT{i}_3


def slot_of_day(dates: pd.Series) -> np.ndarray:
    """0..143 index of the 10-minute slot inside the day."""
    return (dates.dt.hour * 6 + dates.dt.minute // 10).to_numpy()


def build_forecast_frame(df: pd.DataFrame, p: int, daily_lag: bool = True, country: str = "BE") -> pd.DataFrame:
    ly = np.log(df[F.TARGET].astype(float))
    cols: dict[str, pd.Series] = {"date": df["date"], F.TARGET: df[F.TARGET], F.LOG_TARGET: ly}

    # --- past consumption -------------------------------------------------
    for k in range(1, p + 1):
        cols[f"lag{k}"] = ly.shift(k)
    if daily_lag:
        cols["lag_day"] = ly.shift(F.STEPS_PER_DAY)
    past = ly.shift(1)
    for name, w in ROLL_WINDOWS.items():
        r = past.rolling(w)
        for stat in ROLL_STATS:
            if stat == "skew" and w < 6:
                continue  # skewness from 3 points is meaningless
            v = getattr(r, stat)()
            if stat == "skew":
                # a flat window (e.g. 50 Wh for an hour) has no defined skewness; it is symmetric -> 0
                v = v.where(past.rolling(w).std() > 1e-6, 0.0)
            cols[f"roll_{stat}_{name}"] = v

    # --- sensors at tau-1 ------------------------------------------------
    agg = F.aggregate_sensor_features(df)
    deltas = F.delta_features(df)
    exog = pd.concat([df[F.RAW_SENSORS], agg, deltas], axis=1)
    for c in EXOG_LEVELS + EXOG_DELTAS:
        cols[f"{c}_prev"] = exog[c].shift(1)
    # same columns without the shift, only used to compare against "nowcasting"
    for c in EXOG_LEVELS + EXOG_DELTAS:
        cols[f"{c}_now"] = exog[c]

    # --- calendar of tau -------------------------------------------------
    month_frac = (df["date"].dt.month - 1 + (df["date"].dt.day - 1) / 31) / 12
    cols["month_sin"] = np.sin(2 * np.pi * month_frac)
    cols["month_cos"] = np.cos(2 * np.pi * month_frac)
    years = sorted(df["date"].dt.year.unique())
    cal = holidays.country_holidays(country, years=years)
    cols["is_holiday"] = df["date"].dt.date.map(lambda d: int(d in cal))
    cols["slot"] = pd.Series(slot_of_day(df["date"]), index=df.index)
    out = pd.concat([pd.DataFrame(cols), F.time_features(df)], axis=1)

    warmup = max(p, F.STEPS_PER_DAY if daily_lag else 0, max(ROLL_WINDOWS.values())) + 4
    return out.iloc[warmup:].reset_index(drop=True)


def fit_daily_profile(train: pd.DataFrame) -> np.ndarray:
    """Average STL seasonal component per 10-minute slot, fitted on training rows only.

    The STL trend and residual are centred estimates (they use neighbouring
    future values), so they are never used as features. The seasonal shape is
    summarised per slot and then applied to any later period as a lookup table.
    """
    stl = STL(train[F.LOG_TARGET].to_numpy(), period=F.STEPS_PER_DAY, robust=True).fit()
    prof = pd.Series(stl.seasonal).groupby(train["slot"].to_numpy()).mean()
    return prof.reindex(range(F.STEPS_PER_DAY)).to_numpy()


def add_profile_features(frame: pd.DataFrame, profile: np.ndarray) -> pd.DataFrame:
    """Seasonal profile at tau and the deseasonalised last observation."""
    out = frame.copy()
    out["season_profile"] = profile[out["slot"].to_numpy()]
    prev_slot = (out["slot"].to_numpy() - 1) % F.STEPS_PER_DAY
    out["lag1_deseason"] = out["lag1"] - profile[prev_slot]
    return out


def column_groups(p: int) -> dict[str, list[str]]:
    lags = [f"lag{k}" for k in range(1, p + 1)]
    rolling = [f"roll_{s}_{n}" for n, w in ROLL_WINDOWS.items() for s in ROLL_STATS if not (s == "skew" and w < 6)]
    return {
        "lags": lags,
        "lag_day": ["lag_day"],
        "rolling_1h": ["roll_mean_1h", "roll_std_1h", "roll_max_1h"],
        "rolling_all": rolling,
        "calendar": F.CALENDAR,
        "exog_prev": [f"{c}_prev" for c in EXOG_LEVELS + EXOG_DELTAS],
        "exog_now": [f"{c}_now" for c in EXOG_LEVELS + EXOG_DELTAS],
        "profile": ["season_profile", "lag1_deseason"],
        "holiday": ["is_holiday"],
        "month": ["month_sin", "month_cos"],
    }
