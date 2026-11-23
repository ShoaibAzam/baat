"""Check which data sources answer from this machine (one tiny, read-only request each).

No accounts or keys are used. For each source it prints:
  OK          the source answered normally (data is usable from here)
  NEEDS KEY   it answered, but asks for a (free) API key
  BLOCKED     refused for this location/network (HTTP 403/451, TLS refused, "restricted" message)
  ERROR       something else went wrong (timeout, DNS, unexpected reply): try again later

If a source is BLOCKED, we don't use it and don't try to get around it.
The summary is also saved to output/data_sources_check.json.

Run:  python scripts/check_data_sources.py
"""

import json
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

UA = "baat-data-check/1.0"   # generic client name, nothing personal
NOW_MS = int(time.time() * 1000)

# name, purpose, method, url, json body (POST) or None, what a usable answer contains
CHECKS = [
    ("Hugging Face (klines dataset)", "candles for more coins (already used)", "GET",
     "https://huggingface.co/api/datasets/rogerdehe/klines-binance/tree/main", None, "futures"),
    ("Bybit: candles", "price data / paper trading feed", "GET",
     "https://api.bybit.com/v5/market/kline?category=linear&symbol=BTCUSDT&interval=240&limit=1", None, "list"),
    ("Bybit: funding history", "funding rates", "GET",
     "https://api.bybit.com/v5/market/funding/history?category=linear&symbol=BTCUSDT&limit=1", None, "fundingRate"),
    ("Bybit: open interest history", "open interest", "GET",
     "https://api.bybit.com/v5/market/open-interest?category=linear&symbol=BTCUSDT&intervalTime=1d&limit=1", None,
     "openInterest"),
    ("OKX: candles", "price data / paper trading feed", "GET",
     "https://www.okx.com/api/v5/market/history-candles?instId=BTC-USDT-SWAP&bar=4H&limit=1", None, "data"),
    ("OKX: funding history", "funding rates", "GET",
     "https://www.okx.com/api/v5/public/funding-rate-history?instId=BTC-USDT-SWAP&limit=1", None, "fundingRate"),
    ("OKX: open interest stats", "open interest", "GET",
     "https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume?ccy=BTC&period=1D", None, "data"),
    ("Bitget: tickers", "exchange option", "GET",
     "https://api.bitget.com/api/v2/mix/market/tickers?productType=USDT-FUTURES", None, "data"),
    ("Kraken Futures: tickers", "exchange option", "GET",
     "https://futures.kraken.com/derivatives/api/v3/tickers", None, "tickers"),
    ("Hyperliquid: markets", "wallet study, funding (public, read-only)", "POST",
     "https://api.hyperliquid.xyz/info", {"type": "meta"}, "universe"),
    ("Hyperliquid: funding history", "funding rates", "POST",
     "https://api.hyperliquid.xyz/info", {"type": "fundingHistory", "coin": "BTC",
                                         "startTime": NOW_MS - 2 * 86_400_000}, "fundingRate"),
    ("Hyperliquid: leaderboard", "wallet study", "GET",
     "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard", None, "leaderboardRows"),
    ("Coinalyze", "open interest, liquidations (free key)", "GET",
     "https://api.coinalyze.net/v1/exchanges", None, None),
    ("Tardis.dev free sample", "liquidations / OI samples (first day of month)", "HEAD",
     "https://datasets.tardis.dev/v1/bybit/liquidations/2024/01/01/BTCUSDT.csv.gz", None, None),
    ("Deribit: options", "options expiry calendar", "GET",
     "https://www.deribit.com/api/v2/public/get_instruments?currency=BTC&kind=option&expired=false", None, "result"),
    ("Yahoo Finance: CME BTC futures", "CME weekend gaps", "GET",
     "https://query1.finance.yahoo.com/v8/finance/chart/BTC=F?range=5d&interval=1d", None, "chart"),
]

BLOCK_WORDS = ("restricted", "not available in your", "unavailable in your", "forbidden", "region", "country",
               "jurisdiction", "access denied", "blocked")


def check(method, url, body, expect):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"User-Agent": UA, "Accept": "application/json",
                                          **({"Content-Type": "application/json"} if data else {})})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=20, context=ssl.create_default_context()) as r:
            text = r.read(200_000).decode("utf-8", "replace") if method != "HEAD" else ""
            ms = (time.time() - t0) * 1000
            if method == "HEAD" or expect is None or expect in text:
                return "OK", f"HTTP {r.status}", ms
            low = text.lower()
            if any(w in low for w in BLOCK_WORDS):
                return "BLOCKED", "answered with a restriction message", ms
            return "ERROR", f"HTTP {r.status}, unexpected reply: {text[:120]!r}", ms
    except urllib.error.HTTPError as e:
        ms = (time.time() - t0) * 1000
        text = e.read(2000).decode("utf-8", "replace").lower() if e.fp else ""
        if e.code in (401,) or "api key" in text or "api_key" in text or "apikey" in text:
            return "NEEDS KEY", f"HTTP {e.code} (answered; asks for an API key)", ms
        if e.code in (403, 451) or any(w in text for w in BLOCK_WORDS):
            return "BLOCKED", f"HTTP {e.code}", ms
        if e.code == 429:
            return "ERROR", "HTTP 429 (rate limited: try again in a minute)", ms
        return "ERROR", f"HTTP {e.code}", ms
    except ssl.SSLError as e:
        msg = str(e)
        status = "BLOCKED" if "ACCESS_DENIED" in msg.upper() or "HANDSHAKE" in msg.upper() else "ERROR"
        return status, f"TLS: {msg[:100]}", (time.time() - t0) * 1000
    except urllib.error.URLError as e:
        reason = str(e.reason)
        status = "BLOCKED" if "ACCESS_DENIED" in reason.upper() else "ERROR"
        return status, reason[:120], (time.time() - t0) * 1000
    except Exception as e:   # noqa: BLE001 - report anything else as an error
        return "ERROR", f"{type(e).__name__}: {str(e)[:100]}", (time.time() - t0) * 1000


def main() -> None:
    try:
        import sys
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    results = []
    print(f"{'source':<34}{'status':<11}{'time':>8}  detail")
    for name, purpose, method, url, body, expect in CHECKS:
        status, detail, ms = check(method, url, body, expect)
        results.append({"source": name, "purpose": purpose, "status": status, "detail": detail,
                        "ms": round(ms), "url": url})
        print(f"{name:<34}{status:<11}{ms:>6.0f}ms  {detail}")
    counts = {s: sum(r["status"] == s for r in results) for s in ("OK", "NEEDS KEY", "BLOCKED", "ERROR")}
    print("\n" + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    print("BLOCKED sources won't be used. ERROR: run again later; if it persists, paste the line.")
    out = Path("output")
    out.mkdir(exist_ok=True)
    (out / "data_sources_check.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved: {out / 'data_sources_check.json'}")


if __name__ == "__main__":
    main()
