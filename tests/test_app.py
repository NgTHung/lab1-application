import json

import pandas as pd
import pytest
from dash import no_update
from plotly.utils import PlotlyJSONEncoder

import app as A
import config
from core.controls import PRESETS
from core.data import TARGET
from core.forecast import STEPS_PER_WEEK, week_starts
from screen import numbers as N
from screen import predict, what_if, why

BANNED = ("A: ", "B: ", "lags", "Lags")


@pytest.fixture(scope="module")
def week(readings):
    return week_starts(readings)[0]


def zeros():
    return {c: 0 for c in N.KEYS}


def trace(figure, name):
    return next(t for t in figure.data if t.name == name)


def visible_text(component) -> list[str]:
    """Every string a person can read in a piece of layout."""
    if isinstance(component, str):
        return [component]
    if isinstance(component, (list, tuple)):
        return [text for child in component for text in visible_text(child)]
    return visible_text(getattr(component, "children", None) or [])


def request(week, full=True, number=1, **offsets):
    return {"id": number, "week": week, "offsets": {**zeros(), **offsets}, "full": full}


# Step 1 ------------------------------------------------------------------- #
def test_predict_chart_has_actual_and_prediction_for_the_whole_week(week):
    figure = predict.figure(week)
    assert [t.name for t in figure.data][:2] == ["Actual usage", "Next-10-minute prediction"]
    assert all(len(t.x) == STEPS_PER_WEEK for t in figure.data[:2])


def test_usual_day_uses_training_readings_only(readings):
    train = readings[readings["date"] < config.TEST_START]
    weekday_noon = train[(train["date"].dt.day_of_week < 5) & (train["date"].dt.hour == 12)]
    assert N.usual_day()["Weekday"][12] == pytest.approx(weekday_noon[TARGET].mean())
    assert len(N.usual_day()) == 24


# Step 2 ------------------------------------------------------------------- #
def test_what_if_chart_has_both_lines_and_moving_a_slider_changes_one(week):
    plain, warm = what_if.week_figure(week, zeros()), what_if.week_figure(week, {**zeros(), "T_in": 2})
    assert [t.name for t in plain.data] == ["Recorded conditions", "Your changes"]
    assert list(trace(plain, "Recorded conditions").y) == list(trace(warm, "Recorded conditions").y)
    assert list(trace(plain, "Your changes").y) != list(trace(warm, "Your changes").y)


def test_both_lines_match_when_sliders_are_at_zero(week):
    figure = what_if.week_figure(week, zeros())
    assert list(trace(figure, "Recorded conditions").y) == list(trace(figure, "Your changes").y)


def test_what_if_scale_stays_still_for_normal_moves(week):
    plain, warm = what_if.week_figure(week, zeros()), what_if.week_figure(week, {**zeros(), "T_in": 2})
    assert plain.layout.yaxis.range == warm.layout.yaxis.range


def test_presets_stay_inside_the_training_data_in_the_default_week(week):
    for name, values in PRESETS.items():
        assert max(N.outside_shares(week, {**zeros(), **values}).values()) == 0, name


def test_only_presets_the_model_can_use_are_shown():
    text = visible_text(what_if.preset_buttons(["T_out"]))
    assert "Colder outside" in text and "Warmer inside" not in text


def test_preset_sets_every_slider():
    assert what_if.preset_values("Windier", ["T_in", "Windspeed"]) == [0, 5]


def test_screen_shows_only_the_sliders_the_model_uses():
    text = " ".join(visible_text(what_if.slider_panel(["T_out"])))
    assert "Outdoor temperature" in text and "Indoor temperature" not in text


def test_model_without_sliders_says_so(week, monkeypatch):
    monkeypatch.setattr(N, "KEYS", [])
    assert "no condition sliders" in " ".join(visible_text(what_if.layout()))
    assert what_if.effect_figure(week, {}).layout.annotations
    assert A.answer({"id": 1, "week": week, "offsets": {}, "full": True})[1]["conditions"] == {}


def test_conditions_follow_the_slider(week):
    plain, warm = N.conditions(week, zeros()), N.conditions(week, {**zeros(), "T_in": 2})
    assert len(plain["T_in"]) == STEPS_PER_WEEK
    assert warm["T_in"][100] == pytest.approx(plain["T_in"][100] + 2, abs=0.02)
    assert warm["T_out"] == plain["T_out"]


def test_no_range_warning_in_the_default_week(week):
    assert N.outside_shares(week, zeros())["T_in"] == 0


def test_warm_week_is_reported_as_outside_the_training_range(readings):
    assert N.outside_shares(week_starts(readings)[-1], zeros())["T_in"] > 0.5


def test_an_empty_number_box_counts_as_zero(week):
    assert N.clean({"T_in": None, "T_out": 2}) == {"T_in": 0, "T_out": 2}
    assert A.update_effects(week, [None] * len(N.KEYS)).data


# Step 3 ------------------------------------------------------------------- #
def test_compare_lines_start_together_and_then_separate(week):
    figure = why.compare_figure(week)
    assert [t.name for t in figure.data] == ["Actual usage", "Next-10-minute prediction", "What-if forecast"]
    assert all(len(t.x) == 144 for t in figure.data)
    near, far = trace(figure, "Next-10-minute prediction").y, trace(figure, "What-if forecast").y
    assert near[0] == pytest.approx(far[0], abs=0.06) and max(abs(a - b) for a, b in zip(near, far)) > 10


def test_coefficient_chart_shows_the_largest_and_every_slider_input():
    figure = why.coefficient_figure(N.MODEL)
    labels = [y for t in figure.data for y in t.y]
    assert "Last reading" in labels and "Indoor temperature" in labels and "Wind speed" in labels
    assert len(labels) == len(set(labels)) <= 15


def test_coefficient_chart_is_left_out_for_models_without_coefficients():
    class Plain:
        label = "Plain"

        def coefficients(self):
            return None

    assert why.coefficient_figure(Plain()) is None
    assert "relies on" not in " ".join(visible_text(why.layout(Plain())))


# Whole screen ------------------------------------------------------------- #
def test_no_confusing_names_on_screen(week):
    words = visible_text(A.app.layout)
    for figure in (predict.figure(week), what_if.week_figure(week, zeros()), why.compare_figure(week)):
        words += [t.name for t in figure.data] + [a.text for a in figure.layout.annotations]
    words += visible_text(what_if.day_table(week, zeros()))
    assert not [w for w in words if any(b in w for b in BANNED)]


def test_full_answer_has_charts_and_slider_answer_only_what_changed(week):
    base, result, _, _, _ = A.answer(request(week))
    assert base["week"] == result["week"] == week and {"predict", "what", "compare"} <= set(base["charts"])
    assert len(base["dates"]) == STEPS_PER_WEEK and len(base["days"]) == 7
    again, warm, _, _, _ = A.answer(request(week, full=False, T_in=2))
    assert again is no_update and warm["meanAfter"] > result["meanAfter"]
    assert len(warm["after"]) == STEPS_PER_WEEK


def test_answer_repeats_the_request_number_so_the_page_can_send_the_next_one(week):
    assert A.answer(request(week, number=7))[-1] == 7


def test_zero_sliders_give_the_same_numbers_for_both_houses(week):
    base, result, *_ = A.answer(request(week))
    assert result["after"] == base["lines"]["before"]
    assert result["conditions"] == base["conditions"]


def test_answers_can_be_sent_to_the_browser(week):
    text = json.dumps(A.answer(request(week))[:2], cls=PlotlyJSONEncoder)
    assert "NaN" not in text and pd.Timestamp(json.loads(text)[0]["dates"][0]) == N.moment(week, 0)
