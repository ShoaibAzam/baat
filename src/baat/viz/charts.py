import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

UP, DOWN = "#26a69a", "#ef5350"


def price_chart(
    df: pd.DataFrame,
    title: str = "",
    volume: bool = True,
    rsi: pd.Series | None = None,
    template: str = "plotly_dark",
) -> go.Figure:
    """Candlestick chart with optional volume and RSI panels below it.

    Price is always row 1; the other panels follow in the order volume, RSI.
    """
    panels = ["price"] + (["volume"] if volume else []) + (["rsi"] if rsi is not None else [])
    heights = {"price": 0.6, "volume": 0.15, "rsi": 0.25}
    fig = make_subplots(
        rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[heights[p] for p in panels],
    )
    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
            name="Price", increasing_line_color=UP, decreasing_line_color=DOWN,
        ),
        row=1, col=1,
    )
    if volume:
        row = panels.index("volume") + 1
        colors = [UP if c >= o else DOWN for o, c in zip(df["open"], df["close"])]
        fig.add_trace(
            go.Bar(x=df.index, y=df["volume"], marker_color=colors, name="Volume", showlegend=False),
            row=row, col=1,
        )
        fig.update_yaxes(title_text="Volume", row=row, col=1)
    if rsi is not None:
        row = panels.index("rsi") + 1
        fig.add_trace(go.Scatter(x=rsi.index, y=rsi, name=rsi.name or "RSI", line=dict(width=1)), row=row, col=1)
        for y, dash in [(70, "dash"), (50, "dot"), (30, "dash")]:
            fig.add_hline(y=y, line_dash=dash, line_width=1, opacity=0.5, row=row, col=1)
        fig.update_yaxes(title_text="RSI", range=[0, 100], row=row, col=1)

    fig.update_layout(
        title=title, template=template, hovermode="x unified",
        xaxis_rangeslider_visible=False, height=900 if len(panels) > 2 else 750,
        legend=dict(orientation="h", y=1.02, x=0),
    )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    return fig


def add_lines(fig: go.Figure, lines: dict[str, pd.Series], row: int = 1) -> go.Figure:
    """Overlay series (EMAs, VWAP, ...) on a panel."""
    for name, s in lines.items():
        fig.add_trace(go.Scatter(x=s.index, y=s, name=name, line=dict(width=1)), row=row, col=1)
    return fig


def add_pivots(fig: go.Figure, df: pd.DataFrame, high_idx, low_idx, ranked: pd.DataFrame | None = None, top: int = 8) -> go.Figure:
    """Mark swing highs/lows; optionally highlight the ``top`` largest swings with their rank."""
    fig.add_trace(go.Scatter(
        x=df.index[high_idx], y=df["high"].iloc[high_idx], mode="markers", name="Pivot highs",
        marker=dict(symbol="x", size=8, color=DOWN),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index[low_idx], y=df["low"].iloc[low_idx], mode="markers", name="Pivot lows",
        marker=dict(symbol="circle", size=7, color=UP),
    ), row=1, col=1)
    if ranked is not None and len(ranked):
        best = ranked.head(top)
        for kind, symbol, color, pos in [("high", "star", "gold", "top center"),
                                         ("low", "diamond", "violet", "bottom center")]:
            sub = best[best["type"] == kind]
            if len(sub):
                fig.add_trace(go.Scatter(
                    x=sub["timestamp"], y=sub["price"], mode="markers+text",
                    name=f"Top {kind}s", text=[f"#{r}" for r in sub["rank"]], textposition=pos,
                    marker=dict(symbol=symbol, size=14, color=color),
                ), row=1, col=1)
    return fig


def add_levels(fig: go.Figure, levels: pd.DataFrame, top: int = 7) -> go.Figure:
    """Shade the bands of levels ranked ``<= top`` and label them."""
    for lv in levels[levels["rank"] <= top].itertuples():
        fig.add_hrect(
            y0=lv.band_low, y1=lv.band_high, fillcolor="rgba(255, 82, 82, 0.18)",
            layer="below", line_width=0, row=1, col=1,
        )
        fig.add_hline(
            y=lv.price, line_dash="dot", line_color="rgba(255, 82, 82, 0.7)", line_width=1,
            annotation_text=f"#{lv.rank} {lv.price:,.2f} ({lv.touches} touches)",
            annotation_position="top left", row=1, col=1,
        )
    return fig


def add_level_history(fig: go.Figure, roll: pd.DataFrame, top: int = 3) -> go.Figure:
    """Plot where the top ``top`` levels were at each candle (``rolling_levels`` output).

    Each rank gets its own dotted trace, so you can see levels appear, move
    and disappear as new pivots are confirmed.
    """
    colors = ["#ffb74d", "#4fc3f7", "#ba68c8", "#81c784", "#f06292"]
    for r in range(1, top + 1):
        sub = roll[roll["rank"] == r]
        if len(sub):
            fig.add_trace(go.Scatter(
                x=sub["asof"], y=sub["price"], mode="markers", name=f"Level #{r} over time",
                marker=dict(size=3, color=colors[(r - 1) % len(colors)]),
            ), row=1, col=1)
    return fig
