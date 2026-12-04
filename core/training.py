"""Train a model, save it, and load it again."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

import config
from core import features as F


def split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return frame[frame["date"] < config.TEST_START], frame[frame["date"] >= config.TEST_START]


def train_bundle(model, readings: pd.DataFrame) -> dict:
    frame = F.build_frame(readings)
    unknown = [f for f in model.features if f not in frame.columns]
    if unknown:
        raise ValueError(f"Model '{model.name}' uses features that do not exist: {', '.join(unknown)}")
    train, _ = split(frame)
    model.fit(train[model.features].to_numpy(float), train["log_target"].to_numpy(float))
    ranges = {c: (float(train[c].min()), float(train[c].max())) for c in model.controls}
    return {"model": model, "features": list(model.features), "ranges": ranges}


def save_path(name: str, folder: Path) -> Path:
    return Path(folder) / f"{name}.joblib"


def train_and_save(model, readings: pd.DataFrame, folder: Path = config.ARTIFACT_DIR) -> dict:
    bundle = train_bundle(model, readings)
    path = save_path(model.name, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def load_or_train(model, readings: pd.DataFrame, folder: Path = config.ARTIFACT_DIR) -> dict:
    """Use the saved model if its features and sliders still match the code. Otherwise train it."""
    path = save_path(model.name, folder)
    if path.exists():
        bundle = joblib.load(path)
        if bundle["features"] == list(model.features) and set(bundle["ranges"]) == set(model.controls):
            return bundle
    return train_and_save(model, readings, folder)
