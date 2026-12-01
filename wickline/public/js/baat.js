// baat integration (browser side). See ../../BAAT.md.
//
// - BaatFeed: the symbol "BAAT:<bundle>" charts a bundle exported by baat (scripts/wickline_export.py).
//   Any timeframe works: one stored in the bundle is used as is, others are built from a finer one.
// - BaatOverlay: draws the bundle on a chart: pattern geometry (lines, curves, key points, neckline,
//   stop and target), pattern and trade markers, backtest trade lines, raw strategy signals,
//   confluence zones and indicator lines. Times from other timeframes are placed proportionally
//   inside the chart's bars, so a 4h pattern sits correctly on a 15m or a 1D chart.
// - initBaatPanel: the "baat" side panel: open a bundle, toggle layers, read the backtest summary,
//   click through patterns and trades, label patterns Good / Bad / Unsure (keys G / B / U, N / P to
//   move), and run a new baat export (strategy, settings, symbol, timeframe, dates) from the app.

import * as LWC from '../vendor/lightweight-charts.mjs';
import { TradeLines } from './primitives.js';
import { apiUrl } from './env.js';
import { esc, store } from './util.js';

const BAAT_TFS = { '1m': 60, '5m': 300, '15m': 900, '30m': 1800, '1h': 3600, '2h': 7200, '4h': 14400, '1d': 86400 };
const LAYERS = { patterns: true, solo: true, trades: true, signals: false, zones: true, indicators: true };
const UPC = '#26a69a', DNC = '#ef5350';
const LABEL_COLOR = { good: '#26a69a', bad: '#ef5350', unsure: '#f0b90b' };

const cache = new Map();
const listeners = new Set();
const state = { selected: null, labels: {}, bundleName: null };

export const isBaatSymbol = (full) => /^BAAT:/i.test(full || '');
export const layers = () => ({ ...LAYERS, ...store.get('baatLayers', {}) });
const setLayer = (k, on) => { store.set('baatLayers', { ...store.get('baatLayers', {}), [k]: on }); emit(); };
export const onBaatChange = (fn) => listeners.add(fn);
function emit() { listeners.forEach((fn) => { try { fn(); } catch { /* ignore */ } }); }

async function getJson(path, opts) {
  const r = await fetch(apiUrl(path), opts);
  const body = await r.json().catch(() => null);
  if (!r.ok) throw new Error(body?.error || `HTTP ${r.status}`);
  return body;
}

export function loadBundle(name) {
  if (!cache.has(name)) {
    cache.set(name, getJson(`api/baat/bundle?name=${encodeURIComponent(name)}`).catch((e) => { cache.delete(name); throw e; }));
  }
  return cache.get(name);
}

const toBars = (rows) => rows.map(([time, open, high, low, close, volume]) => ({ time, open, high, low, close, volume: volume ?? 0 }));

/** Candles of `sec` seconds from finer ones (UTC buckets; days start at 00:00 UTC). */
function aggregate(bars, sec) {
  const out = [];
  let cur = null;
  for (const b of bars) {
    const t = Math.floor(b.time / sec) * sec;
    if (!cur || cur.time !== t) {
      if (cur) out.push(cur);
      cur = { time: t, open: b.open, high: b.high, low: b.low, close: b.close, volume: b.volume };
    } else {
      cur.high = Math.max(cur.high, b.high);
      cur.low = Math.min(cur.low, b.low);
      cur.close = b.close;
      cur.volume += b.volume;
    }
  }
  if (cur) out.push(cur);
  return out;
}

/** Bars of a bundle for a chart timeframe (stored, or built from the finest stored one that divides it). */
export function bundleBars(bundle, tf) {
  const id = tf.id === '1D' ? '1d' : tf.id;
  if (bundle.bars[id]) return toBars(bundle.bars[id]);
  const finer = Object.keys(bundle.bars).filter((k) => BAAT_TFS[k] && BAAT_TFS[k] < tf.sec && tf.sec % BAAT_TFS[k] === 0 && tf.sec <= 86400)
    .sort((a, b) => BAAT_TFS[b] - BAAT_TFS[a]);
  if (!finer.length) {
    throw new Error(`This bundle has ${Object.keys(bundle.bars).join(', ')} candles; pick one of those (or a multiple up to 1D).`);
  }
  return aggregate(toBars(bundle.bars[finer[0]]), tf.sec);
}

export class BaatFeed {
  constructor(name, tf) {
    this.name = name;
    this.tf = tf;
    this.canLoadMore = false;
    this.bundle = null;
  }

  async loadInitial() {
    this.bundle = await loadBundle(this.name);
    const bars = bundleBars(this.bundle, this.tf);
    const last = bars.at(-1)?.close || 1;
    return {
      meta: {
        symbol: this.bundle.symbol || this.name, name: this.bundle.title || this.name, exchange: 'baat',
        currency: 'USDT', type: 'crypto', precision: last >= 1000 ? 2 : last >= 1 ? 4 : 8, tzOffset: 0,
      },
      bars,
    };
  }

  async loadOlder() { return []; }
  subscribe({ status }) { status?.('closed'); }
  close() {}
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

/** Pattern geometry, stop / target and labels, in fractional bar positions (see BaatOverlay.pos). */
class BaatShapes {
  constructor(overlay) {
    this.o = overlay;
    this.chart = null;
    this.series = null;
    this._views = [{ zOrder: () => 'top', renderer: () => ({ draw: (t) => this.draw(t) }) }];
  }

  attached({ chart, series }) { this.chart = chart; this.series = series; }
  detached() { this.chart = null; this.series = null; }
  updateAllViews() {}
  paneViews() { return this._views; }

  draw(target) {
    const o = this.o;
    if (!this.chart || !this.series || !o.layers.patterns || !o.bundle.patterns?.length) return;
    const ts = this.chart.timeScale();
    const range = ts.getVisibleLogicalRange();
    if (!range) return;
    const X = (t) => ts.logicalToCoordinate(o.pos(t));
    const Y = (p) => this.series.priceToCoordinate(p);
    const ptfSec = BAAT_TFS[o.bundle.pattern_tf] || 14400;
    target.useMediaCoordinateSpace(({ context: ctx }) => {
      for (const p of o.bundle.patterns) {
        const a = o.pos(p.start), b = o.pos(p.signal);
        if (b < range.from - 50 || a > range.to + 50) continue;
        const sel = state.selected === p.id;
        if (state.selected && !sel && o.layers.solo) continue; // "only selected": hide the others
        const label = state.labels[p.card];
        const col = label ? LABEL_COLOR[label] : (p.dir > 0 ? UPC : DNC);
        ctx.globalAlpha = sel || !state.selected ? 1 : 0.2;
        ctx.strokeStyle = col;
        ctx.fillStyle = col;
        ctx.lineWidth = sel ? 2.5 : 1.5;
        ctx.setLineDash([]);
        for (const [[t1, v1], [t2, v2]] of p.lines || []) {
          const x1 = X(t1), x2 = X(t2), y1 = Y(v1), y2 = Y(v2);
          if ([x1, x2, y1, y2].some((v) => v == null)) continue;
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        }
        if (p.curve?.length > 1) {
          ctx.beginPath();
          p.curve.forEach(([t, v], k) => { const x = X(t), y = Y(v); if (x != null && y != null) (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)); });
          ctx.stroke();
        }
        for (const [t, v] of p.points || []) {
          const x = X(t), y = Y(v);
          if (x == null || y == null) continue;
          ctx.beginPath(); ctx.arc(x, y, sel ? 4 : 3, 0, Math.PI * 2); ctx.fill();
        }
        const xs = X(p.signal), xe = ts.logicalToCoordinate(o.pos(p.signal + 12 * ptfSec));
        const level = (v, color, dash, text) => {
          if (v == null || xs == null || xe == null) return;
          const y = Y(v);
          if (y == null) return;
          ctx.strokeStyle = color; ctx.setLineDash(dash); ctx.lineWidth = 1.2;
          ctx.beginPath(); ctx.moveTo(xs, y); ctx.lineTo(xe, y); ctx.stroke();
          if (sel) { ctx.setLineDash([]); ctx.fillStyle = color; ctx.font = '11px sans-serif'; ctx.fillText(text, xe + 3, y + 3); }
        };
        if (p.neckline != null) {
          const xa = X(p.start), y = Y(p.neckline);
          if (xa != null && xs != null && y != null) {
            ctx.strokeStyle = col; ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
            ctx.beginPath(); ctx.moveTo(xa, y); ctx.lineTo(xs, y); ctx.stroke();
          }
        }
        level(p.stop, DNC, [3, 3], 'stop');
        level(p.target, UPC, [6, 3], 'target');
        if (xs != null) {
          const anchor = p.dir > 0 ? (p.points?.length ? Math.min(...p.points.map((q) => q[1])) : p.stop) : (p.points?.length ? Math.max(...p.points.map((q) => q[1])) : p.stop);
          const y = Y(anchor ?? p.neckline);
          if (y != null) {
            ctx.setLineDash([]);
            ctx.font = sel ? 'bold 12px sans-serif' : '11px sans-serif';
            ctx.fillStyle = col;
            const txt = `${p.name}${label ? ` · ${label}` : ''}`;
            ctx.fillText(txt, xs + 4, p.dir > 0 ? y + 16 : y - 8);
          }
        }
      }
      ctx.globalAlpha = 1;
      ctx.setLineDash([]);
    });
  }
}

export class BaatOverlay {
  constructor(view, bundle) {
    this.view = view;
    this.bundle = bundle;
    this.layers = layers();
    this.series = [];
    this.shapes = new BaatShapes(this);
    this.tradeLines = new TradeLines(() => (this.layers.trades ? this.tradeData : null));
    this.tradeData = { trades: [] };
    this.markers = null;
    this.target = null;
    this.unlisten = () => listeners.delete(this.onChange);
    this.onChange = () => { this.layers = layers(); this.render(); };
    listeners.add(this.onChange);
  }

  /** Fractional bar position of a UTC time on this chart (proportional inside the bar it falls in). */
  pos(t) {
    const v = this.view, bars = v.bars;
    if (!bars.length) return 0;
    const i = v.indexAtOrBefore(t + (v.meta.tzOffset || 0));
    if (i < 0) return (t - bars[0].time) / v.tf.sec;
    const frac = Math.min(0.999, Math.max(0, (t + (v.meta.tzOffset || 0) - bars[i].time) / v.tf.sec));
    return i + frac;
  }

  attach(main) {
    if (this.target === main) return;
    this.detachPrimitives();
    this.target = main;
    main.attachPrimitive(this.shapes);
    main.attachPrimitive(this.tradeLines);
    this.markers = LWC.createSeriesMarkers(main, []);
  }

  detachPrimitives() {
    if (!this.target) return;
    try { this.target.detachPrimitive(this.shapes); } catch { /* gone */ }
    try { this.target.detachPrimitive(this.tradeLines); } catch { /* gone */ }
    try { this.markers?.detach(); } catch { /* gone */ }
    this.markers = null;
    this.target = null;
  }

  clearSeries() {
    for (const s of this.series) { try { this.view.chart.removeSeries(s); } catch { /* gone */ } }
    this.series = [];
  }

  /** Line data on this chart's bars: the last value inside each bar. */
  lineData(points) {
    const out = new Map();
    for (const [t, v] of points) {
      if (v == null) continue;
      const i = this.view.indexAtOrBefore(t + (this.view.meta.tzOffset || 0));
      if (i >= 0) out.set(this.view.bars[i].time, v);
    }
    return [...out].map(([time, value]) => ({ time, value }));
  }

  render() {
    const v = this.view, b = this.bundle, L = this.layers;
    if (!v.main || !v.bars.length) return;
    if (this.target !== v.main) this.attach(v.main);
    this.clearSeries();
    if (L.zones && b.zones) {
      for (const [key, color] of [['above', 'rgba(239,83,80,0.35)'], ['below', 'rgba(38,166,154,0.35)']]) {
        const s = v.chart.addSeries(LWC.LineSeries, {
          color, lineWidth: 1, lineType: LWC.LineType.WithSteps, priceLineVisible: false, lastValueVisible: false,
          crosshairMarkerVisible: false, lineStyle: LWC.LineStyle.Dashed,
        }, 0);
        s.setData(this.lineData(b.zones[key]));
        this.series.push(s);
      }
    }
    if (L.indicators) {
      for (const ind of b.indicators || []) {
        const s = v.chart.addSeries(LWC.LineSeries, {
          color: ind.color || '#f0b90b', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false, title: ind.name,
        }, 0);
        s.setData(this.lineData(ind.points));
        this.series.push(s);
      }
    }
    const mk = [];
    const at = (t) => v.bars[Math.max(0, v.indexAtOrBefore(t + (v.meta.tzOffset || 0)))]?.time;
    if (L.patterns) {
      for (const p of b.patterns || []) {
        const lab = state.labels[p.card];
        mk.push({ time: at(p.signal), position: p.dir > 0 ? 'belowBar' : 'aboveBar', shape: p.dir > 0 ? 'arrowUp' : 'arrowDown',
          color: lab ? LABEL_COLOR[lab] : (p.dir > 0 ? UPC : DNC), text: '' });
      }
    }
    if (L.trades) {
      for (const tr of b.trades || []) {
        const long = tr.side === 'long';
        mk.push({ time: at(tr.entry_t), position: long ? 'belowBar' : 'aboveBar', shape: long ? 'arrowUp' : 'arrowDown', color: long ? '#4FA3F7' : '#EC5246', text: tr.id });
        mk.push({ time: at(tr.exit_t), position: long ? 'aboveBar' : 'belowBar', shape: 'circle', color: '#E040FB', text: `${tr.reason} ${tr.r != null ? `${tr.r > 0 ? '+' : ''}${tr.r}R` : ''}` });
      }
    }
    if (L.signals) {
      for (const [t, side] of b.signals || []) {
        mk.push({ time: at(t), position: side > 0 ? 'belowBar' : 'aboveBar', shape: 'circle', color: side > 0 ? 'rgba(79,163,247,0.6)' : 'rgba(236,82,70,0.6)', text: '' });
      }
    }
    mk.sort((a, c) => a.time - c.time);
    this.markers?.setMarkers(mk.filter((m) => m.time != null));
    this.tradeData = {
      trades: (b.trades || []).map((tr) => ({ ei: this.pos(tr.entry_t), ep: tr.entry, xi: this.pos(tr.exit_t), xp: tr.exit, win: (tr.pnl ?? tr.r ?? 0) > 0 })),
    };
    v.chart.timeScale().applyOptions({});  // ask for a redraw of the primitives
  }

  focus(t0, t1) {
    const a = Math.floor(this.pos(t0)), b = Math.ceil(this.pos(t1));
    this.view.focusBars(Math.max(0, a), Math.max(a + 1, b));
  }

  detach() {
    this.detachPrimitives();
    this.clearSeries();
    this.unlisten();
  }
}

// ---------------------------------------------------------------------------
// Panel
// ---------------------------------------------------------------------------

const pct = (x) => (x == null ? '–' : `${(x * 100).toFixed(1)}%`);
const fmtTime = (t) => new Date(t * 1000).toISOString().slice(0, 16).replace('T', ' ');
const METRICS = [['total_return', 'Return', pct], ['trades', 'Trades', (x) => String(Math.round(x))], ['win_rate', 'Win rate', pct],
  ['avg_r', 'Avg R', (x) => x.toFixed(2)], ['profit_factor', 'Profit factor', (x) => x.toFixed(2)], ['max_drawdown', 'Max drawdown', pct],
  ['sharpe', 'Sharpe', (x) => x.toFixed(2)], ['exposure', 'Time in market', pct], ['fees', 'Fees', (x) => x.toFixed(0)]];

export function initBaatPanel({ root, getView }) {
  const el = (sel) => root.querySelector(sel);
  let options = null;

  const currentOverlay = () => getView()?.baat || null;

  async function refreshList(select) {
    const sel = el('#baat-bundle');
    try {
      const { bundles, dir } = await getJson('api/baat/list');
      el('#baat-dir').textContent = dir;
      sel.innerHTML = bundles.length ? bundles.map((b) => `<option value="${esc(b.name)}">${esc(b.name)}</option>`).join('')
        : '<option value="">(no bundles yet: run one below)</option>';
      if (select) sel.value = select;
      el('#baat-msg').textContent = '';
    } catch (e) {
      sel.innerHTML = '<option value="">(baat server not reachable)</option>';
      el('#baat-msg').textContent = `baat endpoints unavailable: ${e.message}. Start the app with "npm start" inside baat/wickline.`;
    }
  }

  async function open(name) {
    if (!name) return;
    const v = getView();
    if (!v) return;
    state.labels = await getJson(`api/baat/labels?name=${encodeURIComponent(name)}`).catch(() => ({}));
    state.bundleName = name;
    state.selected = null;
    // open on the bundle's own timeframe (the strategy's), one load instead of two
    const b = await loadBundle(name).catch(() => null);
    const tf = b?.info?.timeframe === '1d' ? '1D' : b?.info?.timeframe;
    if (tf && b?.bars?.[b.info.timeframe] && v.state.tf !== tf) {
      v.state.tf = tf;
      v.hooks.onTimeframe?.(v, tf);
    }
    if (v.state.symbol === `BAAT:${name}`) v.load(); else v.setSymbol(`BAAT:${name}`);
  }

  function renderInfo() {
    const o = currentOverlay();
    const info = el('#baat-info');
    if (!o) { info.innerHTML = '<p class="muted">Open a bundle to see its patterns and trades.</p>'; el('#baat-patterns').innerHTML = ''; el('#baat-trades').innerHTML = ''; return; }
    const b = o.bundle;
    if (state.bundleName !== b.name) {
      state.bundleName = b.name;
      getJson(`api/baat/labels?name=${encodeURIComponent(b.name)}`).then((l) => { state.labels = l; emit(); }).catch(() => {});
    }
    const m = b.metrics || {};
    const rows = METRICS.filter(([k]) => m[k] != null).map(([k, label, f]) => `<tr><td>${label}</td><td>${esc(f(m[k]))}</td></tr>`).join('');
    const labeled = (b.patterns || []).filter((p) => state.labels[p.card]).length;
    info.innerHTML = `<div class="baat-title">${esc(b.title || b.name)}</div>
      <div class="muted baat-small">${esc(b.info?.strategy || '')} ${b.info?.risk ? `· ${esc(b.info.risk)}` : ''}</div>
      ${rows ? `<table class="baat-metrics">${rows}</table><div class="muted baat-small">Backtest over the whole split; the chart shows the exported window.</div>` : ''}
      <div class="baat-small">${(b.patterns || []).length} patterns on ${esc(b.pattern_tf || '')} (${labeled} labelled) · ${(b.trades || []).length} trades shown</div>`;
    el('#baat-patterns').innerHTML = (b.patterns || []).map((p) => {
      const lab = state.labels[p.card] || '';
      return `<div class="baat-row ${state.selected === p.id ? 'sel' : ''}" data-p="${p.id}">
        <span class="${p.dir > 0 ? 'pos' : 'neg'}">${p.dir > 0 ? '▲' : '▼'}</span> ${esc(p.name)} <span class="muted">${fmtTime(p.signal)}</span>
        <span class="baat-lab">${['good', 'bad', 'unsure'].map((l) => `<button data-label="${l}" class="${lab === l ? `on ${l}` : ''}" title="${l} (${l[0].toUpperCase()})">${l[0].toUpperCase()}</button>`).join('')}</span>
      </div>`;
    }).join('') || '<p class="muted">No patterns in this bundle.</p>';
    el('#baat-trades').innerHTML = (b.trades || []).map((tr) => `<div class="baat-row" data-t="${tr.id}">
      ${esc(tr.id)} <span class="${tr.side === 'long' ? 'pos' : 'neg'}">${tr.side}</span> <span class="muted">${fmtTime(tr.entry_t)}</span>
      <span class="${(tr.r ?? 0) > 0 ? 'pos' : 'neg'}">${tr.r != null ? `${tr.r > 0 ? '+' : ''}${tr.r}R` : ''}</span> <span class="muted">${esc(tr.reason)}</span></div>`).join('')
      || '<p class="muted">No trades in this bundle.</p>';
    const L = layers();
    root.querySelectorAll('[data-layer]').forEach((c) => { c.checked = !!L[c.dataset.layer]; });
  }

  function deselect() {
    if (!state.selected) return;
    root.querySelector(`[data-p="${state.selected}"]`)?.classList.remove('sel');
    state.selected = null;
    emit();
  }

  function select(id) {
    const o = currentOverlay();
    const p = o?.bundle.patterns?.find((q) => q.id === id);
    if (!p) return;
    state.selected = id;
    const ptf = BAAT_TFS[o.bundle.pattern_tf] || 14400;
    o.focus(p.start, p.signal + 12 * ptf);
    emit();
    root.querySelector(`[data-p="${id}"]`)?.scrollIntoView({ block: 'nearest' });
  }

  async function label(card, value) {
    const o = currentOverlay();
    if (!o) return;
    const next = state.labels[card] === value ? '' : value;
    try {
      await getJson('api/baat/label', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: o.bundle.name, card, label: next }) });
      if (next) state.labels[card] = next; else delete state.labels[card];
      emit();
    } catch (e) { el('#baat-msg').textContent = `Couldn't save the label: ${e.message}`; }
  }

  function step(dir) {
    const o = currentOverlay();
    const ps = o?.bundle.patterns || [];
    if (!ps.length) return;
    const i = ps.findIndex((p) => p.id === state.selected);
    select(ps[Math.min(ps.length - 1, Math.max(0, i < 0 ? 0 : i + dir))].id);
  }

  async function loadOptions() {
    try {
      options = await getJson('api/baat/options');
      el('#baat-strategy').innerHTML = options.strategies.map((s) => `<option${s === 'multi_pattern' ? ' selected' : ''}>${esc(s)}</option>`).join('');
      el('#baat-risk').innerHTML = `<option value="">(strategy default)</option>${options.risk_presets.map((r) => `<option>${esc(r)}</option>`).join('')}`;
      el('#baat-tf').innerHTML = options.timeframes.map((t) => `<option${t === '15m' ? ' selected' : ''}>${t}</option>`).join('');
      el('#baat-ptf').innerHTML = `<option value="">(strategy's)</option>${options.timeframes.map((t) => `<option>${t}</option>`).join('')}`;
    } catch (e) { el('#baat-run-msg').textContent = `Can't reach baat (${e.message}).`; }
  }

  async function run() {
    const q = {
      patternsOnly: el('#baat-po').checked, strategy: el('#baat-strategy').value, riskPreset: el('#baat-risk').value,
      symbol: el('#baat-symbol').value.trim().toUpperCase(), tf: el('#baat-tf').value, version: el('#baat-version').value.trim(),
      split: el('#baat-split').value.trim() || 'all', start: el('#baat-start').value, end: el('#baat-end').value,
      patternTf: el('#baat-ptf').value, patterns: el('#baat-pats').value.trim(), ema: el('#baat-ema').value.trim(),
      zones: el('#baat-zones').checked, params: {},
    };
    for (const kv of el('#baat-params').value.split(/[\s;]+/).filter(Boolean)) {
      const [k, ...rest] = kv.split('=');
      if (k && rest.length) q.params[k.trim()] = rest.join('=').trim();
    }
    const msg = el('#baat-run-msg');
    msg.textContent = 'Running baat… (the backtest runs on the whole split; this can take a minute)';
    el('#baat-run').disabled = true;
    try {
      const r = await getJson('api/baat/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(q) });
      msg.textContent = r.log.split('\n').slice(-2).join(' · ');
      cache.delete(r.bundle);
      await refreshList(r.bundle);
      await open(r.bundle);
    } catch (e) { msg.textContent = `Failed: ${e.message}`; } finally { el('#baat-run').disabled = false; }
  }

  root.addEventListener('click', (e) => {
    const lb = e.target.closest('[data-label]');
    const prow = e.target.closest('[data-p]');
    if (lb && prow) {
      const o = currentOverlay();
      const p = o?.bundle.patterns.find((q) => q.id === prow.dataset.p);
      if (p) label(p.card, lb.dataset.label);
      e.stopPropagation();
      return;
    }
    if (prow) return prow.dataset.p === state.selected ? deselect() : select(prow.dataset.p);
    const trow = e.target.closest('[data-t]');
    if (trow) {
      const o = currentOverlay();
      const tr = o?.bundle.trades.find((q) => q.id === trow.dataset.t);
      if (tr) o.focus(tr.entry_t, tr.exit_t);
    }
  });
  root.querySelectorAll('[data-layer]').forEach((c) => c.addEventListener('change', () => setLayer(c.dataset.layer, c.checked)));
  el('#baat-open').addEventListener('click', () => open(el('#baat-bundle').value));
  el('#baat-refresh').addEventListener('click', () => refreshList(el('#baat-bundle').value));
  el('#baat-run').addEventListener('click', run);
  root.querySelectorAll('input, select').forEach((x) => x.addEventListener('keydown', (e) => e.stopPropagation()));
  document.addEventListener('keydown', (e) => {
    if (root.closest('.side-panel')?.hidden || e.target.closest('input, textarea, select') || e.ctrlKey || e.metaKey || e.altKey) return;
    const o = currentOverlay();
    const p = o?.bundle.patterns?.find((q) => q.id === state.selected);
    const k = e.key.toLowerCase();
    if (k === 'escape') { deselect(); } else if (k === 'n') { step(1); e.preventDefault(); } else if (k === 'p') { step(-1); e.preventDefault(); } else if (p && 'gbu'.includes(k) && k) {
      label(p.card, { g: 'good', b: 'bad', u: 'unsure' }[k]);
      e.preventDefault();
    }
  });
  listeners.add(renderInfo);
  window.addEventListener('baat:bundle', renderInfo);
  refreshList();
  loadOptions();
  renderInfo();
}
