"""Step 2: change the conditions and see what the model predicts."""
from __future__ import annotations

import plotly.graph_objects as go
from dash import dcc, html
from plotly.subplots import make_subplots

from core.controls import CONTROLS, PRESETS
from core.forecast import STEPS_PER_DAY
from screen import numbers as N
from screen import parts as P

NO_SLIDERS = "This model has no condition sliders."
HEIGHT = 210


# Charts ------------------------------------------------------------------- #
def week_figure(week: int, offsets: dict) -> go.Figure:
    x, lines = N.week_dates(week), N.week_lines(week, offsets)
    chart = go.Figure()
    for key, name, color, dash in (("before", P.BEFORE_NAME, P.BEFORE, "dot"), ("after", P.AFTER_NAME, P.AFTER, "solid")):
        chart.add_scatter(x=x, y=lines[key].round(1).tolist(), name=name, mode="lines",
                          line=dict(color=color, width=2, dash=dash), hovertemplate="%{y:.0f} Wh")
    P.style(chart, HEIGHT)
    chart.update_xaxes(tickformat="%a %d", hoverformat="%a %d %b, %H:%M", dtick=86_400_000)
    chart.update_yaxes(title="Wh per 10 min", range=N.effect_range(lines))
    return chart


def effect_figure(week: int, offsets: dict) -> go.Figure:
    """Small charts that share one y-axis, so the sliders can be compared."""
    keys = N.KEYS
    if not keys:
        return P.style(go.Figure().add_annotation(text=NO_SLIDERS, showarrow=False), 260)
    chart = make_subplots(rows=1, cols=len(keys), shared_yaxes=True, horizontal_spacing=0.02,
                          subplot_titles=[CONTROLS[k].label for k in keys])
    now = float(N.what_if(week, N.freeze(offsets)).mean())
    for i, (key, (grid, means)) in enumerate(N.curves(week, N.freeze(offsets)).items(), start=1):
        unit, half = CONTROLS[key].unit, CONTROLS[key].span / 2
        chart.add_scatter(x=grid.tolist(), y=means.tolist(), mode="lines", row=1, col=i, showlegend=False,
                          line=dict(color=P.AFTER, width=2), hovertemplate=f"%{{x:+.1f}} {unit}<br>%{{y:.0f}} Wh<extra></extra>")
        chart.add_scatter(x=[offsets.get(key, 0)], y=[now], mode="markers", row=1, col=i, showlegend=False,
                          marker=dict(color=P.AFTER, size=12, line=dict(color=P.SURFACE, width=2)),
                          hovertemplate="now: %{y:.0f} Wh<extra></extra>")
        chart.update_xaxes(title=f"change ({unit})", tickvals=[-half, 0, half], ticktext=[f"-{half:g}", "0", f"+{half:g}"], row=1, col=i)
    P.style(chart, 280)
    chart.update_layout(hovermode="closest", margin=dict(b=56))
    chart.update_annotations(font=dict(size=15, color=P.INK))
    chart.update_yaxes(title="Week average, Wh", row=1, col=1)
    return chart


def day_table(week: int, offsets: dict) -> html.Div:
    lines, rows = N.week_lines(week, offsets), []
    for day in range(7):
        part = slice(day * STEPS_PER_DAY, (day + 1) * STEPS_PER_DAY)
        rows.append([f"{N.moment(week, part.start):%a %d %b}",
                     *(f"{lines[k][part].mean():.0f}" for k in ("actual", "next", "before", "after"))])
    return P.table(["Day", P.ACTUAL_NAME, P.NEXT_NAME, "What-if, recorded conditions", "What-if, your changes"], rows)


def range_warning(week: int, offsets: dict) -> list:
    shares = {k: s for k, s in N.outside_shares(week, offsets).items() if s > 0}
    if not shares:
        return []
    parts = [f"{CONTROLS[k].label}: {max(1, round(100 * s))}% of the week (trained on {N.RANGES[k][0]:.1f} to "
             f"{N.RANGES[k][1]:.1f} {CONTROLS[k].unit})" for k, s in shares.items()]
    return [html.Strong("⚠ Outside the training data. "), "The model is guessing here. " + "; ".join(parts) + "."]


# Controls ----------------------------------------------------------------- #
def slider_panel(keys: list[str]) -> html.Div:
    if not keys:
        return html.Div(html.P(NO_SLIDERS), className="controls")
    boxes = []
    for key in keys:
        c = CONTROLS[key]
        boxes.append(html.Div(className="control", children=[
            html.Label(f"{c.label} ({c.unit})"),
            dcc.Slider(id={"type": "env", "key": key}, min=-c.span, max=c.span, step=c.step, value=0,
                       marks={-c.span: f"-{c.span:g}", 0: "0", c.span: f"+{c.span:g}"}, updatemode="mouseup"),
        ]))
    return html.Div(boxes, className="controls")


def preset_buttons(keys: list[str]) -> list:
    return [html.Button(name, id={"type": "preset", "name": name}, n_clicks=0)
            for name, values in PRESETS.items() if set(values) <= set(keys)]


def preset_values(name: str | None, keys: list[str]) -> list[float]:
    """The slider values for a button. No name means Reset."""
    values = PRESETS.get(name, {})
    return [values.get(k, 0) for k in keys]


def house(side: str, title: str, color: str) -> html.Div:
    return html.Div(className="house", id=f"house-{side}", children=[
        html.Div(id=f"house-{side}-art", className="house-art"),
        html.Div(className="house-text", children=[
            html.Div([html.Span(className="swatch", style={"background": color}), title], className="number-label"),
            html.Div([html.Span("", id=f"house-{side}-wh", className="number-value"),
                      html.Span("", id=f"house-{side}-change", className="change")], className="house-number"),
            html.Div("", id=f"house-{side}-conditions", className="house-conditions")])])


def layout() -> list:
    return [
        html.Div(className="what-if", children=[
            html.Div(className="panel", children=[
                html.H2("Change the conditions"),
                html.P("Each change is added to the recorded values for the whole week."),
                html.Div(className="presets", children=[*preset_buttons(N.KEYS),
                                                        html.Button("Reset", id="reset", n_clicks=0, className="quiet")]),
                slider_panel(N.KEYS),
                html.Div(id="warning", className="warning", role="status"),
            ]),
            html.Div(className="panel", children=[
                html.Div(className="houses", children=[house("a", P.BEFORE_NAME, P.BEFORE), house("b", P.AFTER_NAME, P.AFTER)]),
                html.P(id="week-average", className="week-average"),
                P.graph("what-chart", height=HEIGHT),
                html.P("Brighter windows mean higher predicted usage. This forecast starts from real readings, "
                       "then builds on its own guesses, so it misses exact spikes."),
            ]),
        ]),
        html.Div(className="panel", children=[
            html.H2("Effect of each slider"),
            html.P("Week-average forecast as one slider moves and the others stay where they are. "
                   "This shows what the model learned, not proof of cause."),
            html.Div(P.graph("effects", height=280), className="scroll"),
            html.Details([html.Summary("Show daily averages (Wh per 10 minutes)"), html.Div(id="days")]),
        ]),
    ]
