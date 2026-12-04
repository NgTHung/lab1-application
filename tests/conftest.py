import pytest

import config
from core.data import load_readings


@pytest.fixture(scope="session")
def readings():
    return load_readings(config.DATA_PATH)
