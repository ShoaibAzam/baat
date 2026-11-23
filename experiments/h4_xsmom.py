"""H4 exploration: cross-sectional momentum (long the strongest coins, short the weakest).

Why (written before running): every edge so far was long-only trend, which earns in bull
markets and fails on the broad set of slowly decaying altcoins (H2, H3 on v4). Ranking
coins against each other and shorting the weakest turns that decay into the source of
return, and being long and short at once can earn in bear markets. Documented in
academic work on crypto factors (Liu, Tsyvinski & Wu, 2022).

Design data: the 33 research coins (research_v3.txt), v3, all years. With 33 coins a
quintile is about 6 coins per side, so results are noisy; the real test is a broad
universe (v4: 106 coins).

Run:
    python scripts/compare_portfolios.py experiments/h4_xsmom.py --version v3 --symbols-file experiments/universes/research_v3.txt --jobs 8
"""


def xs(**kw):
    p = dict(lookback=30, skip=0, every="weekly", quantile=0.2, vol_target=0.20)
    p.update(kw)
    return p


CANDIDATES = [
    dict(name="XS mom 30d, long-short, 20% vol", engine="xsmom", params=xs()),
    dict(name="XS mom 14d, long-short, 20% vol", engine="xsmom", params=xs(lookback=14)),
    dict(name="XS mom 60d, long-short, 20% vol", engine="xsmom", params=xs(lookback=60)),
    dict(name="XS mom 90d, long-short, 20% vol", engine="xsmom", params=xs(lookback=90)),
    dict(name="XS mom 30d skip 7d, long-short, 20% vol", engine="xsmom", params=xs(skip=7)),
    dict(name="XS mom 30d, terciles, 20% vol", engine="xsmom", params=xs(quantile=1 / 3)),
    dict(name="XS mom 30d, monthly, 20% vol", engine="xsmom", params=xs(every="monthly")),
    dict(name="XS mom 30d, long-short, no vol target", engine="xsmom", params=xs(vol_target=None)),
    dict(name="XS mom 30d, long only (top fifth), 20% vol", engine="xsmom", params=xs(long_only=True)),
    dict(name="XS mom 30d, top 20 by volume, 20% vol", engine="xsmom", params=xs(top_liquid=20)),
]

NEIGHBOURS = {
    "XS mom 30d, long-short, 20% vol": ["XS mom 14d, long-short, 20% vol", "XS mom 60d, long-short, 20% vol"],
    "XS mom 60d, long-short, 20% vol": ["XS mom 30d, long-short, 20% vol", "XS mom 90d, long-short, 20% vol"],
}
