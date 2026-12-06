"""Feature engineering for the UCI Appliances Energy Prediction dataset.

Every transformation here is motivated by a finding in notebooks/01_eda.ipynb.
All features only use information available at (or before) the row's timestamp,
so they are safe for chronological train/test evaluation:

* calendar features come from the timestamp itself;
* sensor deltas compare the current reading with earlier readings;
* history features use the target shifted by at least one step.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "Appliances"
LOG_TARGET = "log_appliances"

ROOMS = {
    1: "kitchen",
    2: "living room",
    3: "laundry room",
    4: "office",
    5: "bathroom",
    6: "outside (north side)",
    7: "ironing room",
    8: "teenager room",
    9: "parents room",
}
INDOOR = [1, 2, 3, 4, 5, 7, 8, 9]  # sensor 6 sits outside the building
T_IN = [f"T{i}" for i in INDOOR]
RH_IN = [f"RH_{i}" for i in INDOOR]
WEATHER = ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]
NOISE = ["rv1", "rv2"]  # random variables shipped with the dataset

RAW_SENSORS = (
    ["lights"]
    + [c for i in range(1, 10) for c in (f"T{i}", f"RH_{i}")]
    + WEATHER
)

STEPS_PER_HOUR = 6  # 10-minute sampling
STEPS_PER_DAY = 144


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the CSV, parse timestamps and sort chronologically."""
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# Feature blocks
# --------------------------------------------------------------------------- #
def time_features(df: pd.DataFrame, harmonics: int = 3) -> pd.DataFrame:
    """Calendar features.

    The hourly profile has two peaks (late morning, ~18:00), so one sin/cos pair
    is not enough for a linear model; `harmonics` Fourier pairs let the model
    draw a multi-peak daily curve with few parameters.
    """
    t = df["date"]
    out = pd.DataFrame(index=df.index)
    frac_day = (t.dt.hour * 60 + t.dt.minute) / (24 * 60)
    out["nsm"] = (t.dt.hour * 3600 + t.dt.minute * 60).astype(float)
    for k in range(1, harmonics + 1):
        out[f"hour_sin{k}"] = np.sin(2 * np.pi * k * frac_day)
        out[f"hour_cos{k}"] = np.cos(2 * np.pi * k * frac_day)
    dow = t.dt.day_of_week
    out["is_weekend"] = (dow >= 5).astype(int)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["is_night"] = t.dt.hour.isin([0, 1, 2, 3, 4, 5]).astype(int)
    return out


def hour_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot hour of day (hour 0 dropped as reference level)."""
    h = df["date"].dt.hour
    return pd.get_dummies(h, prefix="hour", drop_first=True).astype(int).set_index(df.index)


def aggregate_sensor_features(df: pd.DataFrame) -> pd.DataFrame:
    """Summaries of the indoor sensors.

    Indoor temperatures are pairwise correlated up to ~0.94 and humidities up to
    ~0.90, which inflates coefficient variance. The house-wide mean keeps the
    shared signal; the across-room std and indoor-outdoor gaps keep what differs.
    """
    out = pd.DataFrame(index=df.index)
    out["T_in_mean"] = df[T_IN].mean(axis=1)
    out["T_in_std"] = df[T_IN].std(axis=1)
    out["RH_in_mean"] = df[RH_IN].mean(axis=1)
    out["RH_in_std"] = df[RH_IN].std(axis=1)
    # Exact linear combinations of T_in_mean/T_out and RH_in_mean/RH_out. Useful to
    # read, but they add nothing to a linear model that already has both parts and
    # would make the design matrix rank-deficient, so no feature set uses them.
    out["T_in_minus_out"] = out["T_in_mean"] - df["T_out"]
    out["RH_in_minus_out"] = out["RH_in_mean"] - df["RH_out"]
    out["lights_on"] = (df["lights"] > 0).astype(int)
    return out


def delta_features(df: pd.DataFrame, lags: tuple[int, ...] = (1, 3)) -> pd.DataFrame:
    """Change of each room's temperature / humidity over the last 10 and 30 min.

    Cooking, showering or people entering a room change its micro-climate within
    minutes. The EDA shows the 10-minute kitchen temperature change (dT1) is more
    correlated with log(Appliances) than any raw column. Humidity changes are
    computed too, but cross-validation shows they do not help (see notebook 02).
    """
    out = pd.DataFrame(index=df.index)
    for lag in lags:
        for i in INDOOR:
            out[f"dT{i}_{lag}"] = df[f"T{i}"].diff(lag)
            out[f"dRH{i}_{lag}"] = df[f"RH_{i}"].diff(lag)
    return out


def history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Past consumption (log scale). Only valid for short-term forecasting.

    The target has lag-1 autocorrelation 0.83 on the log scale and a daily echo
    at lag 144, so recent usage is the single strongest predictor. Every column
    is shifted by >= 1 step, so no future information leaks in.
    """
    ly = np.log(df[TARGET])
    out = pd.DataFrame(index=df.index)
    for lag in (1, 2, 3, 6):
        out[f"lag{lag}"] = ly.shift(lag)
    out["lag_day"] = ly.shift(STEPS_PER_DAY)
    past = ly.shift(1)
    out["roll_mean_1h"] = past.rolling(STEPS_PER_HOUR).mean()
    out["roll_std_1h"] = past.rolling(STEPS_PER_HOUR).std()
    out["roll_mean_3h"] = past.rolling(3 * STEPS_PER_HOUR).mean()
    out["roll_max_1h"] = past.rolling(STEPS_PER_HOUR).max()
    return out


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """All candidate features + both target scales, with warm-up rows removed."""
    frame = pd.concat(
        [
            df[["date", TARGET] + RAW_SENSORS],
            time_features(df),
            hour_dummies(df),
            aggregate_sensor_features(df),
            delta_features(df),
            history_features(df),
        ],
        axis=1,
    )
    frame[LOG_TARGET] = np.log(frame[TARGET])
    # first day has no lag_day / rolling values; drop it so all sets share rows
    return frame.iloc[STEPS_PER_DAY:].reset_index(drop=True)


HOUR_FOURIER = [f"hour_{f}{k}" for k in (1, 2, 3) for f in ("sin", "cos")]
CALENDAR = HOUR_FOURIER + ["is_weekend", "dow_sin", "dow_cos"]
HOUR_ONEHOT = [f"hour_{h}" for h in range(1, 24)]
AGGREGATES = ["T_in_mean", "T_in_std", "RH_in_mean", "RH_in_std"]
# Rooms kept individually: strongest univariate links in the EDA, and not
# redundant with each other after the aggregates are added.
KEY_ROOMS = ["T2", "RH_1", "T3", "RH_3", "T8", "RH_8"]
# T6 (copy of T_out), Tdewpoint (derived from T_out/RH_out) and Visibility (no signal) dropped;
# RH_6 kept: the north-facade humidity improves time-series CV.
OUTDOOR_REDUCED = ["T_out", "RH_out", "RH_6", "Windspeed", "Press_mm_hg"]
# temperature changes over 10 and 30 minutes in every indoor room
ACTIVITY = [f"dT{i}_{lag}" for lag in (1, 3) for i in INDOOR]
DELTA_RH = [f"dRH{i}_{lag}" for lag in (1, 3) for i in INDOOR]  # tested, not used
HISTORY = ["lag1", "lag2", "lag3", "lag6", "lag_day", "roll_mean_1h", "roll_std_1h", "roll_mean_3h", "roll_max_1h"]


FEATURE_SETS: dict[str, list[str]] = {
    # 1. everything as shipped (minus the random columns) - the reference point
    "F0_raw": RAW_SENSORS,
    # 2. + calendar: daily / weekly rhythm
    "F1_raw+time": RAW_SENSORS + CALENDAR,
    # 3. collinearity-reduced sensors + calendar
    "F2_reduced+time": ["lights", "lights_on"] + AGGREGATES + KEY_ROOMS + OUTDOOR_REDUCED + CALENDAR,
    # 4. + room micro-climate changes (activity proxies)
    "F3_reduced+time+activity": ["lights", "lights_on"] + AGGREGATES + KEY_ROOMS + OUTDOOR_REDUCED + CALENDAR + ACTIVITY,
    # 5. + past consumption (short-term forecasting framing)
    "F4_full+history": ["lights", "lights_on"] + AGGREGATES + KEY_ROOMS + OUTDOOR_REDUCED + CALENDAR + ACTIVITY + HISTORY,
}


def chronological_split(frame: pd.DataFrame, test_frac: float = 0.25):
    """First (1 - test_frac) of the timeline for training, the rest for testing."""
    cut = int(len(frame) * (1 - test_frac))
    return frame.iloc[:cut].copy(), frame.iloc[cut:].copy()
