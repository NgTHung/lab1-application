"""Lab 1 app: a three-step story about predicting appliance energy.

Run with:  python app.py   then open http://127.0.0.1:8050

The server works out numbers and builds whole charts. The page (assets/story.js)
picks the time, plays the week and cuts the charts, so Play never waits for the server.
"""
from __future__ import annotations

from dash import ALL, ClientsideFunction, Dash, Input, Output, State, ctx, dcc, html, no_update

import config
from core.forecast import STEPS_PER_DAY, STEPS_PER_WEEK
from screen import numbers as N
from screen import parts as P
from screen import predict, what_if, why

STEP_NAMES = ["Predict", "What if?", "Why two lines?"]


def step_buttons() -> html.Nav:
    return html.Nav(className="steps", children=[
        html.Button([html.Span(str(i), className="step-number"), name], id=f"go-{i}", n_clicks=0)
        for i, name in enumerate(STEP_NAMES, start=1)])


def time_bar() -> html.Div:
    return html.Div(id="time-bar", className="time-bar", children=[
        html.Button("Play", id="play", n_clicks=0, className="play", title="Play or pause the week"),
        dcc.RadioItems(id="speed", className="choice", value=1, inline=True,
                       options=[{"label": "1x", "value": 1}, {"label": "4x", "value": 4}]),
        html.Div("", id="now", className="now"),
        html.Div(className="time-track", id="time-track", children=[
            html.Div(id="sky-days", className="sky-days"),
            dcc.Slider(id="step", min=0, max=STEPS_PER_WEEK - 1, step=1, value=18 * 6, updatemode="drag", marks=None,
                       allow_direct_input=False)])])


app = Dash(__name__, title="Appliance energy")
app.layout = html.Main([
    dcc.Store(id="request"), dcc.Store(id="answered"), dcc.Store(id="base"), dcc.Store(id="result"),
    dcc.Store(id="active", data=1),
    dcc.Store(id="settings", data={"keys": N.KEYS, "live": config.LIVE_DRAG}),
    dcc.Interval(id="tick", interval=250, disabled=True),
    html.Header(className="topbar", children=[
        html.Div(className="brand", children=[
            html.Div(P.icon(P.ICONS["zap"]), className="brand-mark"),
            html.Div([html.Div([html.Span(className="live-dot"), "Energy forecast"], className="eyebrow"),
                      html.H1("Appliance energy"),
                      html.P("One Linear Regression model predicts how much energy a home's appliances use in the next "
                             "10 minutes. It uses past readings, the time, temperature, humidity and wind.")])]),
        html.Div(className="week", children=[
            html.Label("Week starting", htmlFor="week"),
            dcc.Dropdown(id="week", clearable=False, value=N.WEEKS[0],
                         options=[{"label": f"{N.READINGS['date'].iloc[w]:%a %d %b %Y}", "value": w} for w in N.WEEKS])]),
    ]),
    step_buttons(),
    time_bar(),
    html.Section(predict.layout(), id="step-1", className="step"),
    html.Section(what_if.layout(), id="step-2", className="step hidden"),
    html.Section(why.layout(), id="step-3", className="step hidden"),
    html.Footer([html.Button("Back", id="back", n_clicks=0, className="quiet"), html.Button("Next", id="next", n_clicks=0)]),
])


def client(name: str, *args, **options):
    app.clientside_callback(ClientsideFunction("story", name), *args, **options)


# assets/live.js sends one request at a time, always with the newest slider values.
app.clientside_callback(
    ClientsideFunction("energy", "queue"), Output("request", "data"),
    Input("week", "value"), Input({"type": "env", "key": ALL}, "value"), Input({"type": "env", "key": ALL}, "drag_value"),
    State("settings", "data"),
)
app.clientside_callback(ClientsideFunction("energy", "done"), Output("answered", "modified_timestamp"),
                        Input("answered", "data"), prevent_initial_call=True)

# assets/story.js: steps, Play and painting.
client("go", Output("active", "data"), *(Input(f"go-{i}", "n_clicks") for i in (1, 2, 3)),
       Input("back", "n_clicks"), Input("next", "n_clicks"), State("active", "data"), prevent_initial_call=True)
client("show", *(Output(f"step-{i}", "className") for i in (1, 2, 3)), *(Output(f"go-{i}", "className") for i in (1, 2, 3)),
       Output("time-bar", "className"), Output("back", "disabled"), Output("next", "disabled"), Input("active", "data"))
client("play", Output("tick", "disabled"), Output("step", "value"), Input("play", "n_clicks"), Input("active", "data"),
       Input("week", "value"), State("tick", "disabled"), State("step", "value"), prevent_initial_call=True)
client("tick", Output("tick", "disabled", allow_duplicate=True), Output("step", "value", allow_duplicate=True),
       Input("tick", "n_intervals"), State("step", "value"), State("speed", "value"), State("tick", "disabled"),
       prevent_initial_call=True)
client("playLabel", Output("play", "children"), Output("play", "className"), Input("tick", "disabled"))
client("paintTime", Output("now", "children"), Output("sky-days", "children"), Input("base", "data"), Input("step", "value"))
client("paintPredict", Output("predict-chart", "figure"), Output("n-predicted", "children"), Output("n-actual", "children"),
       Output("n-off", "children"), Output("n-next", "children"), Output("n-next-label", "children"),
       Input("base", "data"), Input("step", "value"), Input("active", "data"), Input("view", "value"))
client("paintWhatIf", Output("what-chart", "figure"), Output("house-a-wh", "children"), Output("house-b-wh", "children"),
       Output("house-b-change", "children"), Output("house-a-conditions", "children"), Output("house-b-conditions", "children"),
       Output("week-average", "children"), Input("base", "data"), Input("result", "data"), Input("step", "value"),
       Input("active", "data"))
client("paintWhy", Output("compare-chart", "figure"), Output("h-actual", "children"), Output("h-next", "children"),
       Output("h-what", "children"), Input("base", "data"), Input("hours", "value"), Input("active", "data"))


def week_base(week: int) -> dict:
    """Everything about a week that the sliders do not change."""
    zero = {k: 0 for k in N.KEYS}
    lines = N.week_lines(week, zero)
    return {
        "week": week, "dates": N.week_dates(week),
        "days": [f"{N.moment(week, d * STEPS_PER_DAY):%a %d}" for d in range(7)],
        "lines": {k: lines[k].round(1).tolist() for k in ("actual", "next", "before")},
        "conditions": N.conditions(week, zero),
        "charts": {"predict": predict.figure(week).to_plotly_json(), "what": what_if.week_figure(week, zero).to_plotly_json(),
                   "compare": why.compare_figure(week).to_plotly_json()},
    }


@app.callback(
    Output("base", "data"), Output("result", "data"), Output("warning", "children"), Output("days", "children"),
    Output("answered", "data"), Input("request", "data"), prevent_initial_call=True,
)
def answer(request):
    week, offsets = request["week"], N.clean(request["offsets"])
    lines = N.week_lines(week, offsets)
    result = {"week": week, "after": lines["after"].round(1).tolist(), "conditions": N.conditions(week, offsets),
              "top": N.effect_range(lines)[1], "meanActual": float(lines["actual"].mean()),
              "meanBefore": float(lines["before"].mean()), "meanAfter": float(lines["after"].mean())}
    base = week_base(week) if request["full"] else no_update
    return base, result, what_if.range_warning(week, offsets), what_if.day_table(week, offsets), request["id"]


@app.callback(Output("effects", "figure"), Input("week", "value"), Input({"type": "env", "key": ALL}, "value"))
def update_effects(week, values):  # slower, so it waits until a slider is released
    return what_if.effect_figure(week, N.clean(dict(zip(N.KEYS, values))))


@app.callback(Output({"type": "env", "key": ALL}, "value"), Input("reset", "n_clicks"),
              Input({"type": "preset", "name": ALL}, "n_clicks"), prevent_initial_call=True)
def set_sliders(_reset, _presets):
    pressed = ctx.triggered_id
    return what_if.preset_values(None if pressed == "reset" else pressed["name"], N.KEYS)


if __name__ == "__main__":
    app.run(debug=False)
