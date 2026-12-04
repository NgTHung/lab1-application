"""The environment sliders and what each one changes in the raw readings."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

INDOOR_ROOMS = [1, 2, 3, 4, 5, 7, 8, 9]  # sensor 6 is outside the building


@dataclass(frozen=True)
class Control:
    label: str
    unit: str
    span: float                      # the slider goes from -span to +span
    step: float
    columns: tuple[str, ...]         # raw columns the slider moves
    low: float | None = None         # values are kept at or above this
    high: float | None = None        # values are kept at or below this


CONTROLS: dict[str, Control] = {
    "T_in": Control("Indoor temperature", "°C", 3, 0.25, tuple(f"T{i}" for i in INDOOR_ROOMS)),
    "RH_in": Control("Indoor humidity", "% RH", 10, 1, tuple(f"RH_{i}" for i in INDOOR_ROOMS), 0, 100),
    "T_out": Control("Outdoor temperature", "°C", 10, 0.5, ("T_out", "T6")),
    "RH_out": Control("Outdoor humidity", "% RH", 20, 1, ("RH_out", "RH_6"), 0, 100),
    "Windspeed": Control("Wind speed", "m/s", 5, 0.5, ("Windspeed",), 0),
}


# Buttons that set all the sliders at once: these values, and 0 for the rest.
# Keep them small enough to stay inside the training data in the default week.
PRESETS: dict[str, dict[str, float]] = {
    "Warmer inside": {"T_in": 1},
    "Colder outside": {"T_out": -4},
    "Windier": {"Windspeed": 5},
}


def shift_environment(readings: pd.DataFrame, offsets: dict[str, float]) -> pd.DataFrame:
    """Return a copy of the readings with each control's offset added."""
    out = readings.copy()
    for key, amount in offsets.items():
        if not amount:
            continue
        control = CONTROLS[key]
        columns = list(control.columns)
        out[columns] = (out[columns].astype(float) + amount).clip(control.low, control.high)
    return out
