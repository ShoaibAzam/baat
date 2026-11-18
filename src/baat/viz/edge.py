"""Chart of edge-study events: where each prediction started and how it ended."""

import pandas as pd
import plotly.graph_objects as go

HIT, MISS, TIMEOUT, KNOWN = "#2ecc71", "#ff5252", "#9e9e9e", "#64b5f6"


def _segments(x0, y0, x1, y1):
    """Flatten many line segments into one trace's x/y with None gaps."""
    xs, ys = [], []
    for a, b, c, d in zip(x0, y0, x1, y1):
        xs += [a, c, None]
        ys += [b, d, None]
    return xs, ys


def touch_chart(
    df: pd.DataFrame,
    events: pd.DataFrame,
    title: str = "",
    subtitle: str = "",
    template: str = "plotly_dark",
) -> go.Figure:
    """Candles with every level touch drawn as a small story.

    - dotted blue line: the level, from when it first appeared until price
      touched it (the prediction existed in advance);
    - triangle at the touch: up = support (expect price to bounce up),
      down = resistance (expect price to turn down);
    - coloured line from the touch to where it was decided:
      green = hit target, red = hit stop, grey = neither in time;
    - faint ticks mark the target and stop prices for each touch.
    """
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name="Price", increasing_line_color="#78909c", decreasing_line_color="#455a64",
        increasing_fillcolor="#78909c", decreasing_fillcolor="#455a64", opacity=0.9,
    ))

    if len(events):
        ev = events[events["outcome"] != "open"]
        start = ev["known_since"].clip(lower=df.index[0])
        xs, ys = _segments(start, ev["level"], ev["touch_time"], ev["level"])
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", name="Level known in advance",
            line=dict(color=KNOWN, width=1.2, dash="dot"), hoverinfo="skip",
        ))

        for outcome, color, label in [("hit", HIT, "Hit target"), ("miss", MISS, "Hit stop"),
                                      ("timeout", TIMEOUT, "Neither (timed out)")]:
            sub = ev[ev["outcome"] == outcome]
            if sub.empty:
                continue
            # outcome measured from the entry (the level, or the next open for events)
            e_time = sub["entry_time"] if "entry_time" in sub else sub["touch_time"]
            e_ref = sub["entry_ref"] if "entry_ref" in sub else sub["level"]
            # target/stop ticks over the life of each event
            for col, dash in [("target", "dash"), ("stop", "dot")]:
                tx, ty = _segments(e_time, sub[col], sub["end_time"], sub[col])
                fig.add_trace(go.Scatter(
                    x=tx, y=ty, mode="lines", showlegend=False, hoverinfo="skip",
                    line=dict(color=color, width=0.8, dash=dash), opacity=0.35,
                    legendgroup=outcome,
                ))
            lx, ly = _segments(e_time, e_ref, sub["end_time"], sub["exit_price"])
            fig.add_trace(go.Scatter(
                x=lx, y=ly, mode="lines", name=label, legendgroup=outcome,
                line=dict(color=color, width=2.5), hoverinfo="skip",
            ))
            hover = [
                f"<b>{r.side.title()} at {r.level:,.2f}</b> (level rank #{r.rank})<br>"
                f"Known since {r.known_since:%b %d %H:%M}<br>"
                f"Touched {r.touch_time:%b %d %H:%M}<br>"
                f"Target {r.target:,.2f} / stop {r.stop:,.2f}<br>"
                f"<b>{label}</b> after {r.candles} candles ({r.r:+.2f}R)"
                for r in sub.itertuples()
            ]
            fig.add_trace(go.Scatter(
                x=sub["touch_time"], y=sub["level"], mode="markers", name=label,
                legendgroup=outcome, showlegend=False, hovertext=hover, hoverinfo="text",
                marker=dict(
                    symbol=["triangle-up" if d > 0 else "triangle-down" for d in sub["direction"]],
                    size=12, color=color, line=dict(width=1, color="white"),
                ),
            ))
            fig.add_trace(go.Scatter(
                x=sub["end_time"], y=sub["exit_price"], mode="markers", legendgroup=outcome,
                showlegend=False, hoverinfo="skip",
                marker=dict(symbol="circle", size=6, color=color),
            ))

    fig.update_layout(
        title=dict(text=title + (f"<br><sup>{subtitle}</sup>" if subtitle else "")),
        template=template, height=800, hovermode="closest",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.0, x=0, yanchor="bottom"),
        margin=dict(t=120),
    )
    fig.update_yaxes(title_text="Price")
    fig.add_annotation(
        text=("▲ support touch (expect bounce up)   ▼ resistance touch (expect turn down)   "
              "· · · level known before the touch   ━ outcome: green = target first, "
              "red = stop first, grey = neither"),
        xref="paper", yref="paper", x=0, y=-0.08, showarrow=False, font=dict(size=11),
        xanchor="left",
    )
    return fig
