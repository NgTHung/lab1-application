import pandas as pd
import pytest

from core.data import check_readings


@pytest.fixture
def small(readings):
    return readings.head(300).copy()


def test_good_readings_pass(small):
    check_readings(small)


def test_missing_time_is_rejected(small):
    with pytest.raises(ValueError, match="10 minutes apart"):
        check_readings(small.drop(index=50).reset_index(drop=True))


def test_duplicate_time_is_rejected(small):
    with pytest.raises(ValueError, match="10 minutes apart"):
        check_readings(pd.concat([small, small.tail(1)], ignore_index=True))


def test_empty_value_is_rejected(small):
    small.loc[10, "T1"] = float("nan")
    with pytest.raises(ValueError, match="empty.*T1"):
        check_readings(small)


def test_zero_usage_is_rejected(small):
    small.loc[10, "Appliances"] = 0
    with pytest.raises(ValueError, match="above zero"):
        check_readings(small)


def test_missing_column_is_rejected(small):
    with pytest.raises(ValueError, match="RH_out"):
        check_readings(small.drop(columns="RH_out"))
