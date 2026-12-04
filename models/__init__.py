"""Finds models. Each file in this folder with a MODEL class is one model."""
from __future__ import annotations

import importlib
import pkgutil

from models.base import Model


def available_models() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if m.name != "base")


def get_model(name: str) -> Model:
    if name not in available_models():
        raise ValueError(f"No model named '{name}'. Available models: {', '.join(available_models())}")
    return importlib.import_module(f"models.{name}").MODEL()
