"""Chart of detected patterns: swings, the pattern shape, the trigger and the outcome."""

import pandas as pd
import plotly.graph_objects as go

HIT, MISS, TIMEOUT, SWING = "#2ecc71", "#ff5252", "#9e9e9e", "#ffd54f"


def pattern_chart(df: pd.DataFrame, swings: pd.DataFrame, events: pd.DataFrame, title: str = "",
                  subtitle: str = "", template: str = "plotly_dark") -> go.Figure:
    """Candles, the ZigZag swings, each pattern's key points, and how it turned out.

    - yellow line: confirmed ZigZag swings (each known only at its confirmation);
    - thin white line: the pattern's key points (e.g. low, neckline high, low);
    - dashed line: the neckline / trigger level;
    - triangle at the trigger candle: up = expects a rise, down = a fall,
      coloured by outcome; the line from the entry to the exit shows the result.
    """
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="Price",
        increasing_line_color="#78909c", decreasing_line_color="#455a64",
        increasing_fillcolor="#78909c", decreasing_fillcolor="#455a64",
    ))
    sw = swings[(swings["timestamp"] >= df.index[0]) & (swings["timestamp"] <= df.index[-1])]
    fig.add_trace(go.Scatter(x=sw["timestamp"], y=sw["price"], mode="lines+markers", name="Swings (ZigZag)",
                             line=dict(color=SWING, width=1), marker=dict(size=4), opacity=0.7))
    for outcome, color, label in [("hit", HIT, "Hit target"), ("miss", MISS, "Hit stop"),
                                  ("timeout", TIMEOUT, "Neither (timed out)")]:
        sub = events[events["outcome"] == outcome]
        if sub.empty:
            continue
        px, py, nx, ny, ox, oy = [], [], [], [], [], []
        for e in sub.itertuples():
            for p, v in e.points:
                ts = e.signal_time - (e.signal_pos - p) * (df.index[1] - df.index[0])
                px.append(ts); py.append(v)
            px.append(None); py.append(None)
            start_ts = e.signal_time - (e.signal_pos - e.points[0][0]) * (df.index[1] - df.index[0])
            nx += [start_ts, e.signal_time, None]; ny += [e.neckline, e.neckline, None]
            ox += [e.entry_time, e.end_time, None]; oy += [e.entry, e.exit_price, None]
        fig.add_trace(go.Scatter(x=px, y=py, mode="lines", line=dict(color="white", width=1),
                                 opacity=0.6, showlegend=False, hoverinfo="skip", legendgroup=outcome))
        fig.add_trace(go.Scatter(x=nx, y=ny, mode="lines", line=dict(color=color, width=1, dash="dash"),
                                 showlegend=False, hoverinfo="skip", legendgroup=outcome))
        fig.add_trace(go.Scatter(x=ox, y=oy, mode="lines", line=dict(color=color, width=2.5),
                                 name=label, legendgroup=outcome, hoverinfo="skip"))
        hover = [f"<b>{e.pattern}</b><br>Trigger {e.signal_time:%b %d %H:%M}, entry {e.entry:,.2f}<br>"
                 f"Target {e.target:,.2f} / stop {e.stop:,.2f}<br><b>{label}</b> ({e.r:+.2f}R before costs, "
                 f"costs ≈ {e.cost_r:.2f}R)" for e in sub.itertuples()]
        fig.add_trace(go.Scatter(
            x=sub["signal_time"], y=sub["neckline"], mode="markers", showlegend=False, legendgroup=outcome,
            hovertext=hover, hoverinfo="text",
            marker=dict(symbol=["triangle-up" if d > 0 else "triangle-down" for d in sub["direction"]],
                        size=12, color=color, line=dict(width=1, color="white")),
        ))
    fig.update_layout(title=dict(text=title + (f"<br><sup>{subtitle}</sup>" if subtitle else "")),
                      template=template, height=800, hovermode="closest", xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.0, x=0, yanchor="bottom"), margin=dict(t=120))
    return fig


def pattern_snapshot(df: pd.DataFrame, ev, after: int | None = None, template: str = "plotly_dark") -> go.Figure:
    """A small zoomed chart of one detection, for visual review.

    Shows the pattern's lines (cyan), its curve if any (gold, e.g. the cup),
    key points, the trigger candle (triangle), and the stop (red dotted) and
    measured-move target (green dotted) from the trigger onward, plus the
    candles that followed so you can see what happened.
    """
    span = max(int(ev.signal_pos - ev.start_pos), 10)
    after = after if after is not None else max(20, span // 2)
    lo_pos = max(int(ev.start_pos) - max(5, span // 5), 0)
    hi_pos = min(int(ev.signal_pos) + after, len(df) - 1)
    w = df.iloc[lo_pos: hi_pos + 1]
    ts = lambda p: df.index[min(max(int(p), 0), len(df) - 1)]
    fig = go.Figure(go.Candlestick(
        x=w.index, open=w["open"], high=w["high"], low=w["low"], close=w["close"],
        increasing_line_color="#78909c", decreasing_line_color="#455a64",
        increasing_fillcolor="#78909c", decreasing_fillcolor="#455a64", showlegend=False))
    for (p0, y0), (p1, y1) in ev.lines or []:
        fig.add_trace(go.Scatter(x=[ts(p0), ts(p1)], y=[y0, y1], mode="lines", showlegend=False,
                                 line=dict(color="#4dd0e1", width=1.5), hoverinfo="skip"))
    if ev.curve:
        fig.add_trace(go.Scatter(x=[ts(p) for p, _ in ev.curve], y=[v for _, v in ev.curve], mode="lines",
                                 showlegend=False, line=dict(color="#ffd54f", width=2), hoverinfo="skip"))
    if ev.points:
        fig.add_trace(go.Scatter(x=[ts(p) for p, _ in ev.points], y=[v for _, v in ev.points],
                                 mode="markers", showlegend=False, marker=dict(color="white", size=6),
                                 hoverinfo="skip"))
    end = w.index[-1]
    sig = ts(ev.signal_pos)
    for level, color in [(ev.stop_level, MISS), (ev.target_level, HIT)]:
        fig.add_trace(go.Scatter(x=[sig, end], y=[level, level], mode="lines", showlegend=False,
                                 line=dict(color=color, width=1.2, dash="dot"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=[sig], y=[df["close"].iloc[int(ev.signal_pos)]], mode="markers", showlegend=False,
        marker=dict(symbol="triangle-up" if ev.direction > 0 else "triangle-down", size=13,
                    color=HIT if ev.direction > 0 else MISS, line=dict(color="white", width=1)),
        hovertext=f"trigger {sig:%Y-%m-%d %H:%M}", hoverinfo="text"))
    fig.update_layout(template=template, height=320, margin=dict(l=40, r=10, t=10, b=25),
                      xaxis_rangeslider_visible=False, showlegend=False)
    return fig
