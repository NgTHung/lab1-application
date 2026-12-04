"""Colors, names and small pieces shared by the three steps."""
from __future__ import annotations

import plotly.graph_objects as go
from dash import dcc, html

# Each line keeps its name and color on every screen.
ACTUAL_NAME, NEXT_NAME, WHAT_IF_NAME = "Actual usage", "Next-10-minute prediction", "What-if forecast"
BEFORE_NAME, AFTER_NAME = "Recorded conditions", "Your changes"

# Blue, orange and aqua are the same checked colors used in the Lab1 figures.
ACTUAL, BEFORE, AFTER, NEXT = "#8793a3", "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, GRID, SURFACE = "#13243f", "#4a5a70", "#dfe6ee", "#fbfcfe"
FONT = "Bricolage Grotesque, Segoe UI, system-ui, sans-serif"


def style(figure: go.Figure, height: int) -> go.Figure:
    figure.update_layout(height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                         font=dict(family=FONT, size=15, color=INK_2), margin=dict(l=62, r=20, t=40, b=36),
                         hovermode="x unified", legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
                         hoverlabel=dict(bgcolor="#ffffff", font=dict(family=FONT, size=14, color=INK)))
    figure.update_xaxes(gridcolor=GRID, zeroline=False, fixedrange=True)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, fixedrange=True)
    return figure


def graph(id: str, figure: go.Figure | None = None, height: int | None = None) -> dcc.Graph:
    options = {} if figure is None else {"figure": figure}
    size = {"height": f"{height or figure.layout.height}px"}
    return dcc.Graph(id=id, config={"displayModeBar": False, "responsive": True}, style=size, **options)


def number(label: str, id: str, color: str | None = None) -> html.Div:
    swatch = [html.Span(className="swatch", style={"background": color})] if color else []
    return html.Div(className="number", children=[
        html.Div([*swatch, html.Span(label, id=f"{id}-label")], className="number-label"),
        html.Div("", id=id, className="number-value")])


def table(header: list[str], rows: list[list[str]]) -> html.Div:
    return html.Div(className="table-wrap", children=html.Table([
        html.Thead(html.Tr([html.Th(h) for h in header])),
        html.Tbody([html.Tr([html.Td(cell) for cell in row]) for row in rows])]))
