"""Chart of a backtest: trades on the price, the account value, and drawdown."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROFIT, LOSS, LONG, SHORT = "#2ecc71", "#ff5252", "#4fc3f7", "#ffb74d"


def backtest_chart(
    df: pd.DataFrame,
    result,
    buy_hold: pd.Series | None = None,
    title: str = "",
    subtitle: str = "",
    template: str = "plotly_dark",
) -> go.Figure:
    """Three panels sharing the time axis.

    1. Price with every trade: entry marker (blue triangle up = long, orange
       triangle down = short), a dashed line to the exit coloured by result
       (green = profit, red = loss; it only joins entry and exit, the candles
       show the path), faint stop/target lines while it was open, and a gold
       diamond at the exit time for the best price the trade reached.
    2. Account value over time, against buy-and-hold and the starting budget.
    3. Drawdown: how far the account is below its previous peak.
    """
    eq = result.equity
    d = df.loc[eq.index[0]: eq.index[-1]]
    tr = result.trades
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.55, 0.3, 0.15],
                        subplot_titles=("Price and trades", "Account value", "Drawdown"))
    fig.add_trace(go.Candlestick(
        x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"], name="Price",
        increasing_line_color="#78909c", decreasing_line_color="#455a64",
        increasing_fillcolor="#78909c", decreasing_fillcolor="#455a64", showlegend=False,
    ), row=1, col=1)

    if len(tr):
        for won, color, label in [(True, PROFIT, "Winning trade"), (False, LOSS, "Losing trade")]:
            sub = tr[(tr["pnl"] > 0) == won]
            if sub.empty:
                continue
            xs, ys, sx, sy, tx, ty = [], [], [], [], [], []
            for t in sub.itertuples():
                xs += [t.entry_time, t.exit_time, None]
                ys += [t.entry_price, t.exit_price, None]
                sx += [t.entry_time, t.exit_time, None]
                sy += [t.stop, t.stop, None]
                if pd.notna(t.target):
                    tx += [t.entry_time, t.exit_time, None]
                    ty += [t.target, t.target, None]
            fig.add_trace(go.Scatter(x=sx, y=sy, mode="lines", line=dict(color=LOSS, width=0.8, dash="dot"),
                                     opacity=0.4, hoverinfo="skip", showlegend=False, legendgroup=label), row=1, col=1)
            fig.add_trace(go.Scatter(x=tx, y=ty, mode="lines", line=dict(color=PROFIT, width=0.8, dash="dot"),
                                     opacity=0.4, hoverinfo="skip", showlegend=False, legendgroup=label), row=1, col=1)
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=label, legendgroup=label,
                                     line=dict(color=color, width=1.5, dash="dash"), hoverinfo="skip"), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=sub["exit_time"], y=sub["exit_price"], mode="markers", legendgroup=label,
                showlegend=False, marker=dict(symbol="circle", size=6, color=color), hoverinfo="skip",
            ), row=1, col=1)
        if "best_price" in tr:
            fig.add_trace(go.Scatter(
                x=tr["exit_time"], y=tr["best_price"], mode="markers", name="Best price reached",
                marker=dict(symbol="diamond", size=6, color="#ffd54f"),
                hovertext=[f"best {r_:+.2f}R" for r_ in tr["mfe_r"]], hoverinfo="text",
            ), row=1, col=1)
        hover = [
            f"<b>{t.side.title()}</b> {t.entry_time:%b %d %H:%M} at {t.entry_price:,.2f}<br>"
            f"Size {t.qty:g} ({t.notional:,.0f} USDT)<br>"
            f"Stop {t.stop:,.2f}" + (f" / target {t.target:,.2f}" if pd.notna(t.target) else "") + "<br>"
            f"Exit ({t.exit_reason}) {t.exit_time:%b %d %H:%M} at {t.exit_price:,.2f}<br>"
            f"<b>P&L {t.pnl:+,.2f}</b> ({t.r:+.2f}R), fees {t.fees:,.2f}, funding {t.funding:,.2f}<br>"
            f"Best price {t.best_price:,.2f} ({t.mfe_r:+.2f}R)<br>"
            f"Account after: {t.equity_after:,.2f}"
            for t in tr.itertuples()
        ]
        fig.add_trace(go.Scatter(
            x=tr["entry_time"], y=tr["entry_price"], mode="markers", name="Entry (▲ long, ▼ short)",
            hovertext=hover, hoverinfo="text",
            marker=dict(symbol=["triangle-up" if s == "long" else "triangle-down" for s in tr["side"]],
                        color=[LONG if s == "long" else SHORT for s in tr["side"]], size=10,
                        line=dict(width=1, color="white")),
        ), row=1, col=1)

    fig.add_trace(go.Scatter(x=eq.index, y=eq, name="Strategy", line=dict(color="#e0e0e0", width=2)), row=2, col=1)
    if buy_hold is not None:
        fig.add_trace(go.Scatter(x=buy_hold.index, y=buy_hold, name="Buy and hold",
                                 line=dict(color="#7e57c2", width=1.5, dash="dash")), row=2, col=1)
    fig.add_hline(y=result.metrics["initial"], line_dash="dot", line_width=1, opacity=0.6,
                  annotation_text="starting budget", annotation_position="bottom left", row=2, col=1)
    dd = (eq / eq.cummax() - 1) * 100
    fig.add_trace(go.Scatter(x=dd.index, y=dd, name="Drawdown %", fill="tozeroy",
                             line=dict(color=LOSS, width=1), showlegend=False), row=3, col=1)

    fig.update_layout(
        title=dict(text=title + (f"<br><sup>{subtitle}</sup>" if subtitle else "")),
        template=template, height=1000, hovermode="closest", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"), margin=dict(t=130),
    )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="USDT", row=2, col=1)
    fig.update_yaxes(title_text="%", row=3, col=1)
    return fig
