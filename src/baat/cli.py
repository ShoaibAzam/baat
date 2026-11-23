"""Helpers shared by the command-line scripts."""

import sys


def setup_console() -> None:
    """Make printing safe on any console.

    Windows consoles often use a legacy code page (e.g. cp1252) that can't
    show characters such as ≥ → ▲; without this, printing them crashes the
    script. Output becomes UTF-8, and anything the console still can't show
    is replaced instead of raising an error.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def add_risk_args(parser) -> None:
    """The risk options shared by backtest.py, explore.py and trade_gallery.py."""
    from .backtest import RISK_PRESETS

    r = parser.add_argument_group("risk (default: the strategy's own risk setup; any option below changes it)")
    r.add_argument("--risk-preset", choices=sorted(RISK_PRESETS),
                   help="start from a named risk setup instead of the strategy's own")
    r.add_argument("--risk", type=float, help="fraction of equity risked per trade, e.g. 0.01")
    r.add_argument("--stop", help="replace the stop: atr:1.5 | level:0.25 (beyond the strategy's level) | pct:0.02")
    r.add_argument("--max-stop-atr", type=float,
                   help="stricter stop: never further than N ATR from the entry (keeps closer pattern stops)")
    r.add_argument("--max-stop-pct", type=float,
                   help="stricter stop: never further than this fraction of price, e.g. 0.01 = 1%%")
    r.add_argument("--target", help="atr:3 | r:2 (reward/risk) | level (before next level) | none")
    r.add_argument("--stop-atr", type=float, help="shorthand for --stop atr:N")
    r.add_argument("--target-atr", help="shorthand for --target atr:N (or 'none')")
    r.add_argument("--partial-r", type=float, help="take part profit at this many R")
    r.add_argument("--partial-frac", type=float, help="share closed at --partial-r (default 0.5)")
    r.add_argument("--entry", choices=["market", "limit"], help="limit = rest an order at the strategy's price")
    r.add_argument("--limit-bars", type=int, help="candles a limit order stays open")
    r.add_argument("--trail-atr", type=float, help="trailing stop distance in ATR")
    r.add_argument("--trail-after-r", type=float, help="start trailing only after this many R of profit")
    r.add_argument("--trail-mode", choices=["close", "chandelier", "supertrend"], help="what the trail follows")
    r.add_argument("--atr-tf", help="measure ATR for stops/targets/trailing on this timeframe, e.g. 4h or 1d")
    r.add_argument("--breakeven-r", type=float, help="move stop to entry after this many R of profit")
    r.add_argument("--max-bars", type=int, help="exit after this many candles")
    r.add_argument("--min-reward-r", type=float, help="skip trades with less reward than this many R")
    r.add_argument("--ladder-min-r", type=float, help="skip take-profit levels closer than this many R")
    r.add_argument("--daily-loss", type=float, help="stop for the UTC day after this loss, e.g. 0.03")
    r.add_argument("--max-dd", type=float, help="kill switch: stop for good after this drawdown, e.g. 0.2")
    r.add_argument("--max-leverage", type=float)


def risk_from_args(args, strategy=None):
    """The strategy's (or a preset's) risk setup with any command-line changes applied."""
    from dataclasses import replace

    from .backtest import Risk, parse_stop, parse_target, risk_preset

    risk = (risk_preset(args.risk_preset) if args.risk_preset
            else getattr(strategy, "default_risk", None) or Risk())
    changes = {k: v for k, v in {
        "risk_per_trade": args.risk, "entry": args.entry, "limit_bars": args.limit_bars,
        "trail_atr": args.trail_atr, "trail_after_r": args.trail_after_r, "trail_mode": args.trail_mode, "atr_tf": getattr(args, "atr_tf", None),
        "breakeven_r": args.breakeven_r, "max_bars": args.max_bars, "min_reward_r": args.min_reward_r,
        "ladder_min_r": args.ladder_min_r, "max_daily_loss": args.daily_loss, "max_drawdown": args.max_dd,
        "max_leverage": args.max_leverage, "partial_r": args.partial_r, "partial_frac": args.partial_frac,
        "max_stop_atr": args.max_stop_atr, "max_stop_pct": args.max_stop_pct,
    }.items() if v is not None}
    if args.stop or args.stop_atr is not None:
        changes["stop"] = parse_stop(args.stop or f"atr:{args.stop_atr}")
    if args.target or args.target_atr is not None:
        spec = args.target or ("none" if str(args.target_atr).lower() == "none" else f"atr:{args.target_atr}")
        changes["target"] = parse_target(spec)
    return replace(risk, **changes)
