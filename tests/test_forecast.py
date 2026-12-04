import numpy as np
import pytest

import config
from core import features as F
from core.data import TARGET
from core.forecast import STEPS_PER_WEEK, effect_curves, own_forecast, real_lag_forecast, week_starts
from core.metrics import score, score_table
from core.training import split, train_bundle
from models import get_model


@pytest.fixture(scope="module")
def model(readings):
    return train_bundle(get_model("linear_env"), readings)["model"]


@pytest.fixture(scope="module")
def start(readings):
    return week_starts(readings)[0]


def test_training_rows_are_all_before_the_test_start(readings):
    train, test = split(F.build_frame(readings))
    assert train["date"].max() < config.TEST_START <= test["date"].min()


def test_real_lag_scores_match_the_design(readings, model):
    _, test = split(F.build_frame(readings))
    start = len(readings) - len(test)
    result = score(test[TARGET], real_lag_forecast(model, readings, start, len(test)))
    assert result["R2"] == pytest.approx(0.564, abs=0.001)
    assert result["RMSE"] == pytest.approx(58.37, abs=0.05)


def test_fast_prediction_matches_plain_scikit_learn(readings, model):
    train, test = split(F.build_frame(readings))
    X = test[model.features].to_numpy(float)
    np.testing.assert_allclose(model.predict(X), model.estimator.predict(X), atol=1e-9)


def test_first_own_forecast_equals_first_real_lag_forecast(readings, model, start):
    own = own_forecast(model, readings, start, 1)
    assert own[0] == pytest.approx(real_lag_forecast(model, readings, start, 1)[0])


def test_own_forecast_does_not_read_usage_inside_the_week(readings, model, start):
    hidden = readings.copy()
    hidden.loc[start:, TARGET] = 999
    np.testing.assert_array_equal(own_forecast(model, readings, start, 500), own_forecast(model, hidden, start, 500))


def test_own_forecast_feeds_each_prediction_into_the_next(readings, model, start):
    first = own_forecast(model, readings, start, 1)[0]
    filled = readings.copy()
    filled[TARGET] = filled[TARGET].astype(float)
    filled.loc[start, TARGET] = first
    assert own_forecast(model, readings, start, 2)[1] == pytest.approx(own_forecast(model, filled, start + 1, 1)[0])


def test_zero_offsets_change_nothing(readings, model, start):
    zero = {c: 0 for c in model.controls}
    np.testing.assert_array_equal(own_forecast(model, readings, start, 100),
                                  own_forecast(model, readings, start, 100, zero))


def test_warmer_rooms_change_the_week_as_in_the_design(readings, model):
    start = int(np.flatnonzero(readings["date"] == config.TEST_START)[0])
    before = own_forecast(model, readings, start, STEPS_PER_WEEK).mean()
    after = own_forecast(model, readings, start, STEPS_PER_WEEK, {"T_in": 3}).mean()
    assert before == pytest.approx(72.9, abs=0.1)
    assert after == pytest.approx(95.9, abs=0.1)


def test_weeks_start_at_midnight_and_are_complete(readings):
    starts = week_starts(readings)
    dates = readings["date"].iloc[starts]
    assert (dates.dt.hour * 60 + dates.dt.minute == 0).all()
    assert str(dates.iloc[0].date()) == "2016-04-24"
    assert str(dates.iloc[-1].date()) == "2016-05-20"
    assert starts[-1] + STEPS_PER_WEEK <= len(readings)


def test_effect_curve_agrees_with_a_direct_forecast(readings, model, start):
    curves = effect_curves(model, readings, start, {"RH_in": 2}, points=5)
    offsets, means = curves["T_in"]
    direct = own_forecast(model, readings, start, STEPS_PER_WEEK, {"RH_in": 2, "T_in": offsets[-1]}).mean()
    assert means[-1] == pytest.approx(direct)
    assert set(curves) == set(model.controls)


def test_score_table_has_both_lines_and_their_baselines(readings, model):
    rows = score_table(model, readings)
    assert len(rows) == 4
    assert rows[1]["R2"] == pytest.approx(0.47, abs=0.01)  # persistence, as in the Lab1 README
