"""Step 1: the model guesses the next reading, then the real one arrives."""
from __future__ import annotations

import plotly.graph_objects as go
from dash import dcc, html

from screen import numbers as N
from screen import parts as P

HEIGHT = 300


def figure(week: int) -> go.Figure:
    """The whole week. The page cuts it at the chosen time (assets/story.js)."""
    x, lines = N.week_dates(week), N.week_lines(week, {k: 0 for k in N.KEYS})
    chart = go.Figure()
    chart.add_scatter(x=x, y=lines["actual"].tolist(), name=P.ACTUAL_NAME, mode="lines",
                      line=dict(color=P.ACTUAL, width=2), fill="tozeroy", fillcolor="rgba(148, 163, 184, 0.10)",
                      hovertemplate="%{y:.0f} Wh")
    chart.add_scatter(x=x, y=lines["next"].round(1).tolist(), name=P.NEXT_NAME, mode="lines",
                      line=dict(color=P.NEXT, width=2), hovertemplate="%{y:.0f} Wh")
    chart.add_scatter(x=[], y=[], name="Next guess", mode="markers", showlegend=False, hoverinfo="skip",
                      marker=dict(color=P.NEXT, size=12, line=dict(color=P.SURFACE, width=2)))
    P.style(chart, HEIGHT)
    chart.update_xaxes(hoverformat="%a %d %b, %H:%M")
    chart.update_yaxes(title="Wh per 10 min")
    return chart


def usual_day_figure() -> go.Figure:
    chart = go.Figure()
    for (name, values), (color, dash) in zip(N.usual_day().items(), ((P.NEUTRAL, "solid"), (P.WEEKEND, "dash"))):
        chart.add_scatter(x=list(range(24)), y=values.round(1).tolist(), name=name, mode="lines",
                          line=dict(color=color, width=2.5, dash=dash, shape="spline"), hovertemplate="%{y:.0f} Wh")
    P.style(chart, 260)
    chart.update_xaxes(tickvals=list(range(0, 24, 3)), ticktext=[f"{h:02d}:00" for h in range(0, 24, 3)])
    chart.update_yaxes(title="Wh per 10 min", rangemode="tozero")
    return chart


def layout() -> list:
    return [
        html.Div(className="panel", children=[
            html.Div(className="head", children=[
                html.Div([P.heading("Guess the next 10 minutes", "activity"),
                          html.P("The model looks at real past readings and guesses the next one. "
                                 "Press Play: the green dot is the guess, then the grey line shows what really happened.")]),
                dcc.RadioItems(id="view", className="choice", value="day", inline=True,
                               options=[{"label": "24 hours", "value": "day"}, {"label": "Whole week", "value": "week"}])]),
            html.Div(className="numbers", children=[
                P.number("Predicted", "n-predicted", P.NEXT), P.number("Actual", "n-actual", P.ACTUAL),
                P.number("Off by", "n-off"), P.number("Next guess", "n-next", P.NEXT)]),
            P.graph("predict-chart", height=HEIGHT),
        ]),
        html.Div(className="panel", children=[
            P.heading("A usual day", "clock"),
            html.P("Average usage for each hour, from the readings the model was trained on."),
            P.graph("usual-chart", usual_day_figure()),
        ]),
    ]
