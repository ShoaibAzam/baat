# Upstream

This folder is a copy of **Wickline** (https://github.com/keptaduona/wickline),
version 0.1.10, commit `25675b8` ("Bybit and OKX, anchored VWAP, three more
languages"), MIT license (see `LICENSE`, kept unchanged). It bundles TradingView
Lightweight Charts™ v5.3.0 (Apache 2.0, `public/vendor/`), verified identical to
the official npm release (sha256 0b6d1ed4...).

Security review before import (2026-11-25): no install hooks; one runtime
dependency (undici); no obfuscated code outside the vendored chart library; user
scripts run in a worker with network and storage removed; outbound hosts are
public market data, news and GitHub only; Electron hardened (contextIsolation,
sandbox, no nodeIntegration); CI workflows least-privilege. Nothing malicious found.

The first commit adding this folder is the unmodified upstream code; later
commits on the `viz` branch add the baat integration (see `BAAT.md`).
