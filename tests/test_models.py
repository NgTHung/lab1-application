import numpy as np
import pytest
from sklearn.linear_model import Ridge

import config
from core.forecast import own_forecast
from core.training import load_or_train, train_bundle
from models import available_models, get_model
from models.base import Model


class Dummy(Model):
    name, label = "dummy", "Dummy"
    features = ["lag1", "hour_sin1", "T_out"]
    controls = ["T_out"]

    def make_estimator(self):
        return Ridge()


def test_active_model_exists():
    assert config.ACTIVE_MODEL in available_models()


def test_unknown_model_gives_a_helpful_error():
    with pytest.raises(ValueError, match="linear_env"):
        get_model("not_a_model")


def test_a_new_model_file_is_found_by_its_name(tmp_path, monkeypatch):
    import models

    (tmp_path / "teammate.py").write_text(
        "from sklearn.linear_model import Lasso\n"
        "from models.base import Model\n"
        "class TeammateModel(Model):\n"
        "    name, label = 'teammate', 'Teammate'\n"
        "    features, controls = ['lag1', 'RH_in'], ['RH_in']\n"
        "    def make_estimator(self):\n"
        "        return Lasso(alpha=0.01)\n"
        "MODEL = TeammateModel\n"
    )
    monkeypatch.setattr(models, "__path__", [*models.__path__, str(tmp_path)])
    assert "teammate" in available_models()
    assert get_model("teammate").controls == ["RH_in"]


def test_any_scikit_learn_model_can_forecast(readings):
    bundle = train_bundle(Dummy(), readings)
    out = own_forecast(bundle["model"], readings, 16000, 50, {"T_out": 5})
    assert out.shape == (50,) and np.isfinite(out).all() and (out > 0).all()


def test_unknown_feature_gives_a_helpful_error(readings):
    class Bad(Dummy):
        features = ["lag1", "nope"]

    with pytest.raises(ValueError, match="nope"):
        train_bundle(Bad(), readings)


def test_training_range_comes_from_training_rows_only(readings):
    low, high = train_bundle(Dummy(), readings)["ranges"]["T_out"]
    assert (low, high) == (pytest.approx(-5.0), pytest.approx(19.72, abs=0.1))


def test_saved_model_is_reused_and_retrained_when_its_features_change(readings, tmp_path):
    first = load_or_train(get_model("linear_env"), readings, tmp_path)
    saved = tmp_path / "linear_env.joblib"
    stamp = saved.stat().st_mtime_ns
    again = load_or_train(get_model("linear_env"), readings, tmp_path)
    assert saved.stat().st_mtime_ns == stamp
    assert again["features"] == first["features"]

    changed = get_model("linear_env")
    changed.features = changed.features[:-1]
    assert load_or_train(changed, readings, tmp_path)["features"] == changed.features
    assert saved.stat().st_mtime_ns != stamp


def test_linear_model_gives_one_coefficient_per_feature(readings, tmp_path):
    load_or_train(get_model("linear_env"), readings, tmp_path)
    model = load_or_train(get_model("linear_env"), readings, tmp_path)["model"]  # from disk
    assert list(model.coefficients()) == model.features
    assert list(model.coefficients().values()) == pytest.approx(list(model.estimator[-1].coef_))


def test_a_model_does_not_have_to_give_coefficients():
    assert Dummy().coefficients() is None


def test_features_have_plain_names():
    from core.features import feature_label

    assert feature_label("lag1") == "Last reading"
    assert feature_label("lag6") == "Reading 60 min ago"
    assert feature_label("T_in") == "Indoor temperature"
    assert feature_label("my_new_feature") == "my_new_feature"


def test_presets_use_real_sliders_and_stay_inside_their_range():
    from core.controls import CONTROLS, PRESETS

    for values in PRESETS.values():
        assert all(abs(v) <= CONTROLS[k].span for k, v in values.items())


def test_scores_use_the_names_shown_in_the_app(readings):
    from core.metrics import score_table

    model = load_or_train(get_model("linear_env"), readings)["model"]
    assert [r["name"] for r in score_table(model, readings)] == [
        "Next-10-minute prediction", "Same as last reading", "What-if forecast", "Same time last week"]
