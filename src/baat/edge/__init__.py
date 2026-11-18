"""Edge study: do S/R levels make price react more often than chance?

A *touch* is a candle that reaches a level the strategy already knew about
(causal levels as of the previous candle), approaching from one side. Each
touch is then followed forward until price either moves ``target_atr`` ATR
away from the level in the expected direction (*hit*), breaks
``stop_atr`` ATR through it (*miss*), or neither happens within
``horizon`` candles (*timeout*).

The same measurement on *placebo* levels (the real levels moved up or down
by a random distance) shows what to expect by chance.
"""

from .touches import find_touches, resolve_touches
from .study import EdgeStudy, run_edge_study, summarize

__all__ = ["find_touches", "resolve_touches", "EdgeStudy", "run_edge_study", "summarize"]
