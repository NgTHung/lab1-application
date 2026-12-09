"""Step 3: one model, two ways to use it, and how good each one is."""
from __future__ import annotations

import plotly.graph_objects as go
from dash import dcc, html

from core.controls import CONTROLS
from core.features import feature_label
from core.forecast import STEPS_PER_DAY
from screen import numbers as N
from screen import parts as P

HEIGHT = 300


def compare_figure(week: int) -> go.Figure:
    """The first day. Both lines start from the same real readings."""
    x, lines = N.week_dates(week)[:STEPS_PER_DAY], N.week_lines(week, {k: 0 for k in N.KEYS})
    chart = go.Figure()
    for key, name, color, dash in (("actual", P.ACTUAL_NAME, P.ACTUAL, "solid"), ("next", P.NEXT_NAME, P.NEXT, "solid"),
                                   ("before", P.WHAT_IF_NAME, P.BEFORE, "dot")):
        chart.add_scatter(x=x, y=lines[key][:STEPS_PER_DAY].round(1).tolist(), name=name, mode="lines",
                          line=dict(color=color, width=2, dash=dash), hovertemplate="%{y:.0f} Wh")
    P.style(chart, HEIGHT)
    top = max(lines[k][:STEPS_PER_DAY].max() for k in ("actual", "next", "before"))
    chart.update_xaxes(tickformat="%H:%M", hoverformat="%a %d %b, %H:%M", dtick=6 * 3_600_000,
                       range=[x[0], N.moment(week, STEPS_PER_DAY).isoformat()])
    chart.update_yaxes(title="Wh per 10 min", range=[0, float(1.08 * top)])
    return chart


def coefficient_figure(model) -> go.Figure | None:
    values = model.coefficients()
    if not values:
        return None
    ranked = sorted(values, key=lambda name: -abs(values[name]))
    shown = [n for i, n in enumerate(ranked) if i < 10 or n in CONTROLS]
    chart = go.Figure()
    for name, color, chosen in (("Past readings and time", P.NEUTRAL, [n for n in shown if n not in CONTROLS]),
                                ("Conditions (the sliders)", P.AFTER, [n for n in shown if n in CONTROLS])):
        if chosen:
            chart.add_bar(x=[values[n] for n in chosen], y=[feature_label(n) for n in chosen], name=name, orientation="h",
                          marker=dict(color=color, cornerradius=4), hovertemplate="%{y}: %{x:+.3f}<extra></extra>")
    P.style(chart, 90 + 28 * len(shown))
    chart.update_layout(hovermode="closest", barmode="overlay", bargap=0.35, margin=dict(l=180, b=50))
    chart.update_yaxes(categoryorder="array", categoryarray=[feature_label(n) for n in shown][::-1], showgrid=False,
                     tickfont=dict(family=P.FONT, size=13, color=P.NEUTRAL))
    chart.update_xaxes(title="change in log usage", zeroline=True, zerolinecolor=P.INK_2)
    return chart


def chain(rows: list[str]) -> html.Div:
    """Small boxes: r is a real reading, g is one of the model's own guesses, n is the new guess."""
    words = {"r": ("real", "chip real"), "g": ("guess", "chip guess"), "n": ("new guess", "chip new")}
    return html.Div(className="chain", children=[
        html.Div(className="chain-row", children=[
            html.Span(time, className="chain-time"), *(html.Span(words[c][0], className=words[c][1]) for c in row)])
        for time, row in zip(("First", "10 min later", "20 min later"), rows)])


def way(title: str, color: str, text: str, rows: list[str], score: dict, baseline: dict) -> html.Div:
    return html.Div(className="panel", children=[
        html.H3([P.swatch(color), title]),
        html.P(text), chain(rows),
        html.Div(className="score", children=[
            html.Span(f"R² {score['R2']:.2f}", className="number-value"),
            html.Span(f"Baseline ({baseline['name'].lower()}): {baseline['R2']:.2f}")])])


def layout(model=None) -> list:
    model = model or N.MODEL
    near, near_base, far, far_base = N.SCORES
    coefficients = coefficient_figure(model)
    blocks = [
        html.Div(className="ways", children=[
            way(P.NEXT_NAME, P.NEXT, "Always uses real readings. Good at exact usage.",
                ["rrrn", "rrrn", "rrrn"], near, near_base),
            way(P.WHAT_IF_NAME, P.BEFORE, "Builds on its own guesses. Good at slider effects, weak at exact usage.",
                ["rrrn", "rrgn", "rggn"], far, far_base)]),
        html.Div(className="panel", children=[
            P.heading("Watch them separate", "split"),
            html.P("Same model, same start. Drag to see what happens as the what-if forecast goes longer without a real reading. "
                   "It uses the recorded conditions here, so your changes do not matter."),
            dcc.Slider(id="hours", min=0, max=STEPS_PER_DAY - 1, step=1, value=STEPS_PER_DAY - 1, updatemode="drag",
                       marks={h * 6: f"{h} h" for h in (0, 6, 12, 18)}, allow_direct_input=False),
            html.Div(className="numbers", children=[
                P.number("Actual", "h-actual", P.ACTUAL), P.number(P.NEXT_NAME, "h-next", P.NEXT),
                P.number(P.WHAT_IF_NAME, "h-what", P.BEFORE)]),
            P.graph("compare-chart", height=HEIGHT)]),
    ]
    if coefficients:
        blocks.append(html.Div(className="panel", children=[
            P.heading("What the model relies on", "bars"),
            html.P("Each bar shows how the prediction changes when one input rises by its typical amount (one standard "
                   "deviation) and the others stay the same. Right means higher, left means lower. Inputs that move "
                   "together share their effect, so do not read one bar alone."),
            P.graph("coefficients", coefficients)]))
    blocks.append(html.Div(className="panel", children=[
        P.heading("How accurate is it?", "target"),
        html.P(f"{model.label}. Scores use test data only. Higher R² is better; lower RMSE and MAE are better."),
        P.table(["Method", "Measured on", "R²", "RMSE (Wh)", "MAE (Wh)"],
                [[r["name"], r["period"], f"{r['R2']:.2f}", f"{r['RMSE']:.1f}", f"{r['MAE']:.1f}"] for r in N.SCORES])]))
    return blocks
