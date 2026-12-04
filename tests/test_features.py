import importlib.util

import numpy as np
import pytest

import config
from core import features as F
from core.controls import shift_environment

LAB1 = config.ROOT.parent / "Lab1" / "train_model.py"


@pytest.fixture(scope="module")
def frame(readings):
    return F.build_frame(readings)


@pytest.mark.skipif(not LAB1.exists(), reason="Lab1 folder is not next to the app")
def test_shared_features_match_lab1(readings, frame):
    spec = importlib.util.spec_from_file_location("lab1_train", LAB1)
    lab1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab1)
    expected = lab1.build_features(readings)
    assert (frame["date"].to_numpy() == expected["date"].to_numpy()).all()
    assert F.USAGE + F.CALENDAR == lab1.FEATURES
    # Lab1's rolling std drifts by about 1e-8 on flat hours; ours is exact.
    np.testing.assert_allclose(frame[lab1.FEATURES], expected[lab1.FEATURES], atol=1e-6)


def test_environment_is_from_ten_minutes_earlier(readings, frame):
    row = frame.iloc[0]
    before = readings[readings["date"] < row["date"]].iloc[-1]
    assert row["T_out"] == before["T_out"]
    assert row["RH_in"] == pytest.approx(before[[f"RH_{i}" for i in (1, 2, 3, 4, 5, 7, 8, 9)]].mean())


def test_future_readings_do_not_change_earlier_features(readings, frame):
    changed = readings.copy()
    cut = 5000
    cols = [c for c in changed.columns if c != "date"]
    changed[cols] = changed[cols].astype(float)
    changed.loc[cut:, cols] = changed.loc[cut:, cols] * 2 + 1
    other = F.build_frame(changed)
    n = cut - F.HISTORY + 1  # the row at `cut` still only uses earlier readings
    np.testing.assert_array_equal(frame[F.ALL].iloc[:n], other[F.ALL].iloc[:n])


def test_indoor_temperature_shift_moves_every_indoor_room_but_not_outdoors(readings):
    base, out = readings.head(10), shift_environment(readings.head(10), {"T_in": 2.0})
    np.testing.assert_allclose(out["T1"], base["T1"] + 2)
    np.testing.assert_allclose(out["T9"], base["T9"] + 2)
    np.testing.assert_allclose(out["T6"], base["T6"])
    np.testing.assert_allclose(out["T_out"], base["T_out"])


def test_outdoor_shift_also_moves_the_outdoor_room_sensor(readings):
    out = shift_environment(readings.head(10), {"T_out": -3.0})
    np.testing.assert_allclose(out["T6"], readings.head(10)["T6"] - 3)


def test_humidity_stays_between_0_and_100(readings):
    assert shift_environment(readings, {"RH_out": 20})["RH_out"].max() == 100
    assert shift_environment(readings, {"RH_out": -100})["RH_out"].min() == 0


def test_wind_never_goes_below_zero(readings):
    assert shift_environment(readings, {"Windspeed": -5})["Windspeed"].min() == 0


def test_shift_does_not_change_the_original(readings):
    before = readings.head(5).copy()
    shift_environment(readings, {"T_in": 2.0, "Windspeed": 3})
    assert readings.head(5).equals(before)
