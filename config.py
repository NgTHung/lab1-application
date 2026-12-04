"""Settings for the app. Change ACTIVE_MODEL to switch models."""
from pathlib import Path

import pandas as pd

# The name of a file in models/ (without .py).
ACTIVE_MODEL = "linear_env"

# True: the chart updates while a slider is being dragged.
# False: it updates when the slider is released. Use this for slow models.
LIVE_DRAG = True

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "energydata_complete.csv"
ARTIFACT_DIR = ROOT / "artifacts"

# First test reading, the same split as Lab1/train_model.py.
TEST_START = pd.Timestamp("2016-04-23 17:50:00")
