"""Colors, names and small pieces shared by the three steps."""
from __future__ import annotations

from urllib.parse import quote

import plotly.graph_objects as go
from dash import dcc, html

# Each line keeps its name and color on every screen.
ACTUAL_NAME, NEXT_NAME, WHAT_IF_NAME = "Actual usage", "Next-10-minute prediction", "What-if forecast"
BEFORE_NAME, AFTER_NAME = "Recorded conditions", "Your changes"

# Dark dashboard palette (ui-ux-pro-max "Smart Home / IoT", Dark Mode OLED). The same values are
# CSS tokens in assets/style.css. Each series is also told apart by line style, not by hue alone.
ACTUAL, BEFORE, AFTER, NEXT = "#94a3b8", "#60a5fa", "#fb923c", "#22c55e"
INK, INK_2, GRID, SURFACE = "#f8fafc", "#94a3b8", "rgba(148, 163, 184, 0.14)", "#131c2e"
NEUTRAL, WEEKEND = "#cbd5e1", "#7dd3fc"
FONT = "Fira Sans, Segoe UI, system-ui, sans-serif"
MONO = "Fira Code, Cascadia Mono, Consolas, monospace"


def style(figure: go.Figure, height: int) -> go.Figure:
    figure.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(family=FONT, size=14, color=INK_2), margin=dict(l=62, r=16, t=40, b=36),
                         hovermode="x unified", legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0,
                                                            font=dict(color="#cbd5e1")),
                         hoverlabel=dict(bgcolor="#1b2336", bordercolor="#3a4862",
                                         font=dict(family=FONT, size=13, color=INK)))
    for update in (figure.update_xaxes, figure.update_yaxes):
        update(gridcolor=GRID, zeroline=False, fixedrange=True, linecolor="#26324a",
               tickfont=dict(family=MONO, size=12, color=INK_2), title_font=dict(size=13, color=INK_2))
    figure.update_xaxes(showspikes=True, spikemode="across", spikethickness=1, spikecolor="#475569", spikedash="dot")
    return figure


def swatch(color: str) -> html.Span:
    return html.Span(className="swatch", style={"background": color, "boxShadow": f"0 0 10px {color}88"})


def icon(svg_path: str) -> html.Span:
    """A decorative line icon drawn with a CSS mask (24x24 path data, Lucide style)."""
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' "
           f"stroke-linecap='round' stroke-linejoin='round'><path d='{svg_path}'/></svg>")
    data = "data:image/svg+xml," + quote(svg, safe=" ='/:")
    return html.Span(className="icon", style={"--i": f'url("{data}")'}, **{"aria-hidden": "true"})


# Lucide-style icon paths.
ICONS = {
    "zap": "M13 2 3 14h9l-1 8 10-12h-9l1-8z",
    "activity": "M22 12h-4l-3 9L9 3l-3 9H2",
    "clock": "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20zM12 6v6l4 2",
    "sliders": "M21 4h-7M10 4H3M21 12h-9M8 12H3M21 20h-5M12 20H3M14 2v4M8 10v4M16 18v4",
    "home": "M3 10.5 12 3l9 7.5V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z",
    "trend": "M22 7l-8.5 8.5-5-5L2 17M16 7h6v6",
    "split": "M16 3h5v5M8 3H3v5M12 22v-8.3a4 4 0 0 0-1.17-2.87L3 3M15 9l6-6",
    "bars": "M3 3v18h18M8 17V9M13 17V5M18 17v-6",
    "target": "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20zM12 18a6 6 0 1 0 0-12 6 6 0 0 0 0 12zM12 14a2 2 0 1 0 0-4 2 2 0 0 0 0 4z",
}


def heading(text: str, name: str) -> html.H2:
    return html.H2([html.Span(icon(ICONS[name]), className="title-icon"), text], className="title")


def graph(id: str, figure: go.Figure | None = None, height: int | None = None) -> dcc.Graph:
    options = {} if figure is None else {"figure": figure}
    size = {"height": f"{height or figure.layout.height}px"}
    return dcc.Graph(id=id, config={"displayModeBar": False, "responsive": True}, style=size, **options)


def number(label: str, id: str, color: str | None = None) -> html.Div:
    dot = [swatch(color)] if color else []
    return html.Div(className="number", children=[
        html.Div([*dot, html.Span(label, id=f"{id}-label")], className="number-label"),
        html.Div("", id=id, className="number-value")])


def _numeric(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def table(header: list[str], rows: list[list[str]]) -> html.Div:
    return html.Div(className="table-wrap", children=html.Table([
        html.Thead(html.Tr([html.Th(h) for h in header])),
        html.Tbody([html.Tr([html.Td(cell, className="num" if _numeric(cell) else None) for cell in row]) for row in rows])]))
