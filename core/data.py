"""Load the readings and stop early if they would give wrong lag features."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.controls import CONTROLS

TARGET = "Appliances"
STEP = pd.Timedelta(minutes=10)
REQUIRED = ["date", TARGET] + [c for control in CONTROLS.values() for c in control.columns]


def check_readings(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    empty = [c for c in REQUIRED if df[c].isna().any()]
    if empty:
        raise ValueError(f"These columns have empty values: {', '.join(empty)}")
    if not (df["date"].diff().dropna() == STEP).all():
        raise ValueError("Readings must be exactly 10 minutes apart, or the lags would be wrong")
    if (df[TARGET] <= 0).any():
        raise ValueError(f"Every {TARGET} reading must be above zero, because the model uses its log")


def load_readings(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    if "date" in df.columns:
        df = df.sort_values("date").reset_index(drop=True)
    check_readings(df)
    return df
