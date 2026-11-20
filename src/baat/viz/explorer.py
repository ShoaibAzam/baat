"""Interactive, TradingView-style explorer: switch timeframes and inspect patterns and trades yourself.

Built on TradingView's open-source Lightweight Charts library (loaded from a
CDN, or inlined for offline use). One self-contained HTML file holds:

- candles for several timeframes (e.g. 1d, 4h, 1h, 15m, 5m) and 1m candles
  around each trade, switchable with buttons; the visible time range is kept
  when switching, so you can drill down into a pattern;
- pattern drawings (lines, cup curves, key points, trigger markers), snapped
  to whichever timeframe is shown;
- trades: entry/exit markers, stop and target lines;
- optional confluence zones (nearest zone above and below);
- a list of trades and patterns: click one to jump to it.
"""

import html
import json

import numpy as np
import pandas as pd

LWC_CDN = "https://unpkg.com/lightweight-charts@4.2.3/dist/lightweight-charts.standalone.production.js"
TF_SECONDS = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "2h": 7200,
              "4h": 14400, "6h": 21600, "8h": 28800, "12h": 43200, "1d": 86400}


def _ts(t) -> int:
    return int(pd.Timestamp(t).timestamp())


def _candles(df: pd.DataFrame) -> list:
    t = (df.index.as_unit("s").asi8).tolist()
    cols = [df[c].round(2).tolist() for c in ("open", "high", "low", "close")]
    vol = df["volume"].round(3).tolist()
    return [[a, o, h, l, c, v] for a, o, h, l, c, v in zip(t, *cols, vol)]


def _f(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 2)


def build_explorer(frames: dict, title: str, default_tf: str, patterns: pd.DataFrame | None = None,
                   pattern_frame: pd.DataFrame | None = None, pattern_tf: str = "", trades: pd.DataFrame | None = None,
                   zones: pd.DataFrame | None = None, zones_tf: str = "", subtitle: str = "",
                   inline_js: str | None = None) -> str:
    """Build the explorer page.

    frames: {timeframe: candles} (the 1m frame may cover only windows around trades).
    patterns / pattern_frame: detections and the candles they were found on (positions -> times).
    trades: a backtest's trades table. zones: confluence_zones output on ``zones_tf`` candles.
    """
    data = {"tfs": {tf: _candles(df) for tf, df in frames.items()},
            "tfSeconds": {tf: TF_SECONDS[tf] for tf in frames}, "defaultTf": default_tf,
            "patterns": [], "trades": [], "zones": None}
    if patterns is not None and len(patterns) and pattern_frame is not None:
        idx = pattern_frame.index
        t = lambda p: _ts(idx[min(max(int(p), 0), len(idx) - 1)])
        for k, ev in enumerate(patterns.itertuples()):
            data["patterns"].append({
                "id": f"p{k}", "name": ev.pattern, "tf": pattern_tf, "dir": int(ev.direction),
                "signal": t(ev.signal_pos), "start": t(ev.start_pos),
                "lines": [[[t(a), _f(u)], [t(b), _f(v)]] for (a, u), (b, v) in (ev.lines or [])],
                "curve": [[t(p), _f(v)] for p, v in ev.curve] if ev.curve else [],
                "points": [[t(p), _f(v)] for p, v in (ev.points or [])],
                "neckline": _f(ev.neckline), "stop": _f(ev.stop_level), "target": _f(ev.target_level),
            })
    if trades is not None and len(trades):
        for k, tr in enumerate(trades.itertuples()):
            data["trades"].append({
                "id": f"t{k}", "side": tr.side, "entry_t": _ts(tr.entry_time), "entry": _f(tr.entry_price),
                "exit_t": _ts(tr.exit_time), "exit": _f(tr.exit_price), "stop": _f(tr.initial_stop),
                "final_stop": _f(tr.stop), "target": _f(tr.target) if tr.target is not None else None,
                "reason": tr.exit_reason, "r": round(float(tr.r), 2),
                "best": _f(getattr(tr, "best_price", np.nan)), "partial": _f(getattr(tr, "partial_price", np.nan)),
            })
    if zones is not None and len(zones):
        zt = (zones.index.as_unit("s").asi8).tolist()
        data["zones"] = {"tf": zones_tf,
                         "above": [[a, _f(v)] for a, v in zip(zt, zones["zone_above_1"]) if _f(v) is not None],
                         "below": [[a, _f(v)] for a, v in zip(zt, zones["zone_below_1"]) if _f(v) is not None]}
    lib = f"<script>{inline_js}</script>" if inline_js else f'<script src="{LWC_CDN}"></script>'
    payload = json.dumps(data, separators=(",", ":"))
    return TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__SUBTITLE__", subtitle) \
        .replace("__LIB__", lib).replace("__DATA__", payload)


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
__LIB__
<style>
:root { --bg:#131722; --panel:#1e222d; --text:#d1d4dc; --muted:#868993; --accent:#2962ff; --up:#26a69a; --down:#ef5350; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:14px system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }
header { padding:10px 16px; border-bottom:1px solid #2a2e39; }
h1 { font-size:17px; margin:0 0 4px; } .sub { color:var(--muted); font-size:12px; }
.bar { display:flex; flex-wrap:wrap; gap:6px; align-items:center; padding:8px 16px; border-bottom:1px solid #2a2e39; }
.bar button { background:var(--panel); color:var(--text); border:1px solid #2a2e39; border-radius:4px; padding:5px 10px; cursor:pointer; }
.bar button.on { background:var(--accent); border-color:var(--accent); color:#fff; }
.bar label { color:var(--muted); margin-left:8px; cursor:pointer; user-select:none; }
.wrap { display:flex; height:calc(100vh - 110px); min-height:420px; }
#chart { flex:1; min-width:0; position:relative; }
#legend { position:absolute; left:10px; top:6px; z-index:3; font-size:12px; color:var(--muted); pointer-events:none; }
aside { width:320px; overflow:auto; border-left:1px solid #2a2e39; background:var(--panel); }
aside h2 { font-size:13px; margin:10px 12px 6px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
.item { padding:7px 12px; border-bottom:1px solid #2a2e39; cursor:pointer; font-size:12.5px; line-height:1.35; }
.item:hover { background:#2a2e39; } .pos { color:var(--up); } .neg { color:var(--down); }
#note { color:#ffb74d; font-size:12px; margin-left:10px; }
@media (max-width:800px) { .wrap { flex-direction:column; height:auto; } #chart { height:60vh; } aside { width:100%; max-height:40vh; } }
</style></head><body>
<header><h1>__TITLE__</h1><div class="sub">__SUBTITLE__</div></header>
<div class="bar" id="tfbar"></div>
<div class="wrap"><div id="chart"><div id="legend"></div></div><aside id="side"></aside></div>
<script>
const D = __DATA__;
const el = document.getElementById("chart");
const chart = LightweightCharts.createChart(el, {
  layout: { background: { color: "#131722" }, textColor: "#d1d4dc" },
  grid: { vertLines: { color: "#1f2430" }, horzLines: { color: "#1f2430" } },
  timeScale: { timeVisible: true, secondsVisible: false, borderColor: "#2a2e39" },
  rightPriceScale: { borderColor: "#2a2e39" }, crosshair: { mode: 0 }, autoSize: true,
});
const candles = chart.addCandlestickSeries({ upColor: "#26a69a", downColor: "#ef5350", wickUpColor: "#26a69a",
  wickDownColor: "#ef5350", borderVisible: false });
const volume = chart.addHistogramSeries({ priceScaleId: "vol", priceFormat: { type: "volume" } });
chart.priceScale("vol").applyOptions({ scaleMargins: { top: 0.85, bottom: 0 } });
const show = { patterns: true, trades: true, zones: !!D.zones, volume: true };
let tf = D.defaultTf, overlays = [];
const snap = (t) => t - (t % D.tfSeconds[tf]);
const tfRange = () => { const c = D.tfs[tf]; return c.length ? [c[0][0], c[c.length - 1][0]] : [0, 0]; };
function inData(t) {                     // 1m only covers windows around trades
  if (tf !== "1m") { const r = tfRange(); return t >= r[0] && t <= r[1] + D.tfSeconds[tf]; }
  return D.tfs["1m"].length && bsearch(D.tfs["1m"], snap(t));
}
function bsearch(arr, t) { let lo = 0, hi = arr.length - 1; while (lo <= hi) { const m = (lo + hi) >> 1;
  if (arr[m][0] === t) return true; if (arr[m][0] < t) lo = m + 1; else hi = m - 1; } return false; }
function line(points, opts) {
  const pts = []; let last = -1;
  for (const [t, v] of points) { if (v === null) continue; const s = snap(t); if (!inData(s)) continue;
    if (s > last) { pts.push({ time: s, value: v }); last = s; } else if (s === last) pts[pts.length - 1].value = v; }
  if (pts.length < 2) return null;
  const ser = chart.addLineSeries(Object.assign({ lineWidth: 1, priceLineVisible: false, lastValueVisible: false,
    crosshairMarkerVisible: false }, opts));
  ser.setData(pts); overlays.push(ser); return ser;
}
function draw() {
  overlays.forEach(s => chart.removeSeries(s)); overlays = [];
  const c = D.tfs[tf];
  candles.setData(c.map(r => ({ time: r[0], open: r[1], high: r[2], low: r[3], close: r[4] })));
  volume.setData(show.volume ? c.map(r => ({ time: r[0], value: r[5], color: r[4] >= r[1] ? "#26a69a55" : "#ef535055" })) : []);
  const markers = [];
  if (show.patterns) for (const p of D.patterns) {
    const col = p.dir > 0 ? "#4dd0e1" : "#ffb74d";
    for (const seg of p.lines) line(seg, { color: col, lineWidth: 2 });
    if (p.curve.length) line(p.curve, { color: "#ffd54f", lineWidth: 2 });
    if (inData(snap(p.signal))) markers.push({ time: snap(p.signal), position: p.dir > 0 ? "belowBar" : "aboveBar",
      color: col, shape: p.dir > 0 ? "arrowUp" : "arrowDown", text: p.name });
  }
  if (show.trades) for (const t of D.trades) {
    const up = t.side === "long", good = t.r > 0;
    if (inData(snap(t.entry_t))) markers.push({ time: snap(t.entry_t), position: up ? "belowBar" : "aboveBar",
      color: up ? "#2962ff" : "#ff9800", shape: up ? "arrowUp" : "arrowDown", text: (up ? "BUY " : "SELL ") + t.entry });
    if (inData(snap(t.exit_t))) markers.push({ time: snap(t.exit_t), position: up ? "aboveBar" : "belowBar",
      color: good ? "#26a69a" : "#ef5350", shape: "circle", text: t.reason + " " + (t.r > 0 ? "+" : "") + t.r + "R" });
    line([[t.entry_t, t.stop], [t.exit_t, t.stop]], { color: "#ef5350", lineStyle: 2 });
    if (t.target !== null) line([[t.entry_t, t.target], [t.exit_t, t.target]], { color: "#26a69a", lineStyle: 2 });
    if (t.partial !== null) line([[t.entry_t, t.partial], [t.exit_t, t.partial]], { color: "#4dd0e1", lineStyle: 1 });
    line([[t.entry_t, t.entry], [t.exit_t, t.exit]], { color: good ? "#26a69a" : "#ef5350", lineStyle: 1, lineWidth: 2 });
  }
  if (show.zones && D.zones) {
    line(D.zones.above, { color: "#ef535099", lineStyle: 3 }); line(D.zones.below, { color: "#26a69a99", lineStyle: 3 });
  }
  markers.sort((a, b) => a.time - b.time);
  candles.setMarkers(markers);
  document.getElementById("note").textContent = tf === "1m" ? "1m candles are only stored around trades" : "";
}
function setTf(next) {
  const r = chart.timeScale().getVisibleRange();
  tf = next; draw();
  document.querySelectorAll("#tfbar button.tf").forEach(b => b.classList.toggle("on", b.dataset.tf === tf));
  if (r) try { chart.timeScale().setVisibleRange(r); } catch (e) {}
}
function jump(from, to) {
  const pad = Math.max((to - from) * 0.6, D.tfSeconds[tf] * 40);
  chart.timeScale().setVisibleRange({ from: from - pad, to: to + pad });
}
// toolbar
const bar = document.getElementById("tfbar");
for (const t of Object.keys(D.tfs).sort((a, b) => D.tfSeconds[b] - D.tfSeconds[a])) {
  const b = document.createElement("button"); b.textContent = t; b.className = "tf"; b.dataset.tf = t;
  b.onclick = () => setTf(t); bar.appendChild(b);
}
for (const [k, label] of [["patterns", "Patterns"], ["trades", "Trades"], ["zones", "Zones"], ["volume", "Volume"]]) {
  if (k === "zones" && !D.zones) continue;
  const l = document.createElement("label"); const c = document.createElement("input"); c.type = "checkbox";
  c.checked = show[k]; c.onchange = () => { show[k] = c.checked; draw(); }; l.append(c, " " + label); bar.appendChild(l);
}
const note = document.createElement("span"); note.id = "note"; bar.appendChild(note);
// side lists
const side = document.getElementById("side");
if (D.trades.length) {
  side.insertAdjacentHTML("beforeend", `<h2>Trades (${D.trades.length})</h2>`);
  for (const t of D.trades) {
    const d = document.createElement("div"); d.className = "item";
    const when = new Date(t.entry_t * 1000).toISOString().slice(0, 16).replace("T", " ");
    d.innerHTML = `<b>${t.side}</b> ${when} · <span class="${t.r > 0 ? "pos" : "neg"}">${t.r > 0 ? "+" : ""}${t.r}R</span><br>` +
      `<span style="color:#868993">${t.entry} → ${t.exit} (${t.reason})</span>`;
    d.onclick = () => jump(t.entry_t, t.exit_t); side.appendChild(d);
  }
}
if (D.patterns.length) {
  side.insertAdjacentHTML("beforeend", `<h2>Patterns (${D.patterns.length}, found on ${D.patterns[0].tf})</h2>`);
  for (const p of D.patterns) {
    const d = document.createElement("div"); d.className = "item";
    const when = new Date(p.signal * 1000).toISOString().slice(0, 16).replace("T", " ");
    d.innerHTML = `<span class="${p.dir > 0 ? "pos" : "neg"}">${p.dir > 0 ? "▲" : "▼"}</span> <b>${p.name}</b><br>` +
      `<span style="color:#868993">breakout ${when}</span>`;
    d.onclick = () => jump(p.start, p.signal); side.appendChild(d);
  }
}
// legend
const legend = document.getElementById("legend");
chart.subscribeCrosshairMove(p => {
  const d = p.seriesData && p.seriesData.get(candles);
  if (!d) { legend.textContent = tf; return; }
  const t = new Date(p.time * 1000).toISOString().slice(0, 16).replace("T", " ");
  legend.textContent = `${tf}  ${t}  O ${d.open}  H ${d.high}  L ${d.low}  C ${d.close}`;
});
setTf(tf);
if (D.trades.length) jump(D.trades[0].entry_t, D.trades[0].exit_t); else chart.timeScale().fitContent();
</script></body></html>"""
