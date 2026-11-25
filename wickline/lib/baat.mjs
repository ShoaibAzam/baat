// baat integration (server side). See ../BAAT.md.
//
//   GET  /api/baat/list               bundles in <baat>/output/wickline (name, title, size, time)
//   GET  /api/baat/bundle?name=X      one bundle (JSON written by baat's scripts/wickline_export.py)
//   GET  /api/baat/labels?name=X      labels saved for a bundle ({card: label})
//   POST /api/baat/label              {name, card, label} -> <baat>/experiments/labels/wickline/<name>.json
//   GET  /api/baat/options            strategies, pattern families, risk presets (asks baat once)
//   POST /api/baat/run                runs baat's exporter with checked arguments, returns {bundle}
//
// These endpoints are for this computer only: no CORS header (other sites can't read them), the
// Host header must be localhost (no DNS rebinding), and anything that writes or runs needs a
// same-origin JSON request (a cross-site form or fetch can't send one without a preflight, which
// this server refuses). The run endpoint never uses a shell and accepts only whitelisted values.

import { readFile, writeFile, readdir, stat, mkdir } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const BAAT_ROOT = path.resolve(process.env.BAAT_ROOT || path.join(HERE, '..', '..'));
const BUNDLE_DIR = path.resolve(process.env.BAAT_BUNDLE_DIR || path.join(BAAT_ROOT, 'output', 'wickline'));
const LABEL_DIR = path.resolve(process.env.BAAT_LABEL_DIR || path.join(BAAT_ROOT, 'experiments', 'labels', 'wickline'));
const PYTHON = process.env.BAAT_PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
const NAME = /^[A-Za-z0-9._-]{1,120}$/;
const LABELS = new Set(['good', 'bad', 'unsure', '']);
const MAX_BODY = 16 * 1024;

function send(res, status, body) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(JSON.stringify(body));
}

const LOCAL_HOST = /^(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/i;

function localOnly(req) {
  return LOCAL_HOST.test(req.headers.host || '');
}

function sameOriginJson(req) {
  const origin = req.headers.origin;
  const host = req.headers.host || '';
  if (origin && origin !== `http://${host}`) return false;
  return /^application\/json\b/i.test(req.headers['content-type'] || '');
}

async function readBody(req) {
  let size = 0;
  const chunks = [];
  for await (const c of req) {
    size += c.length;
    if (size > MAX_BODY) throw Object.assign(new Error('Request too large'), { status: 413 });
    chunks.push(c);
  }
  try { return JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}'); } catch {
    throw Object.assign(new Error('Bad JSON'), { status: 400 });
  }
}

async function listBundles() {
  let names = [];
  try { names = (await readdir(BUNDLE_DIR)).filter((f) => f.endsWith('.json') && NAME.test(f.slice(0, -5))); } catch { return []; }
  const out = [];
  for (const f of names) {
    const s = await stat(path.join(BUNDLE_DIR, f)).catch(() => null);
    if (s) out.push({ name: f.slice(0, -5), bytes: s.size, modified: s.mtimeMs });
  }
  return out.sort((a, b) => b.modified - a.modified);
}

async function readLabels(name) {
  try { return JSON.parse(await readFile(path.join(LABEL_DIR, `${name}.json`), 'utf8')); } catch { return {}; }
}

// --- running baat's exporter ---------------------------------------------------------------

let options = null;
let running = false;

function runPython(args, timeoutMs) {
  return new Promise((resolve) => {
    const child = spawn(PYTHON, [path.join(BAAT_ROOT, 'scripts', 'wickline_export.py'), ...args], {
      cwd: BAAT_ROOT, shell: false, windowsHide: true, env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
    });
    let out = '', err = '';
    const timer = setTimeout(() => child.kill('SIGKILL'), timeoutMs);
    child.stdout.on('data', (d) => { out += d; if (out.length > 1e6) out = out.slice(-1e6); });
    child.stderr.on('data', (d) => { err += d; if (err.length > 1e5) err = err.slice(-1e5); });
    child.on('error', (e) => { clearTimeout(timer); resolve({ code: -1, out, err: String(e.message) }); });
    child.on('close', (code) => { clearTimeout(timer); resolve({ code, out, err }); });
  });
}

async function getOptions() {
  if (options) return options;
  const r = await runPython(['--list-json'], 120000);
  if (r.code !== 0) throw Object.assign(new Error(`baat isn't reachable (${PYTHON}): ${(r.err || r.out).trim().split('\n').slice(-2).join(' ')}`), { status: 503 });
  options = JSON.parse(r.out.trim().split('\n').at(-1));
  return options;
}

const RE = {
  symbol: /^[A-Z0-9]{2,20}USDT$/, version: /^[A-Za-z0-9_-]{1,20}$/, split: /^[A-Za-z0-9_-]{1,20}$/,
  date: /^\d{4}-\d{2}-\d{2}$/, ema: /^\d{1,3}(,\d{1,3}){0,3}$/, pkey: /^[a-z_][a-z0-9_]{0,30}$/, pval: /^[A-Za-z0-9._,-]{1,40}$/,
  name: /^[A-Za-z0-9._-]{1,100}$/,
};

/** Checked argument list for scripts/wickline_export.py from the panel's request. */
export function buildArgs(q, opts) {
  const args = [];
  const bad = (what) => { throw Object.assign(new Error(`Invalid ${what}`), { status: 400 }); };
  if (q.patternsOnly) args.push('--patterns-only');
  else {
    if (!opts.strategies.includes(q.strategy)) bad('strategy');
    args.push('--strategy', q.strategy);
    const params = q.params || {};
    if (typeof params !== 'object' || Object.keys(params).length > 12) bad('params');
    for (const [k, v] of Object.entries(params)) {
      if (!RE.pkey.test(k) || !RE.pval.test(String(v))) bad(`param ${k}`);
      args.push('--param', `${k}=${v}`);
    }
    if (q.riskPreset) { if (!opts.risk_presets.includes(q.riskPreset)) bad('risk preset'); args.push('--risk-preset', q.riskPreset); }
  }
  if (!RE.symbol.test(q.symbol || '')) bad('symbol');
  args.push('--symbol', q.symbol);
  if (!opts.timeframes.includes(q.tf)) bad('timeframe');
  args.push('--tf', q.tf);
  if (q.version) { if (!RE.version.test(q.version)) bad('version'); args.push('--version', q.version); }
  if (q.split) { if (!RE.split.test(q.split)) bad('split'); args.push('--split', q.split); }
  for (const k of ['start', 'end']) if (q[k]) { if (!RE.date.test(q[k])) bad(k); args.push(`--${k}`, q[k]); }
  if (q.patternTf) { if (!opts.timeframes.includes(q.patternTf)) bad('pattern timeframe'); args.push('--pattern-tf', q.patternTf); }
  if (q.patterns) {
    const fams = String(q.patterns).split(',');
    if (q.patterns !== 'all' && !fams.every((f) => opts.patterns.includes(f))) bad('patterns');
    args.push('--pattern', q.patterns);
  }
  if (q.ema) { if (!RE.ema.test(q.ema)) bad('ema'); args.push('--ema', q.ema); }
  if (q.zones) args.push('--zones');
  if (q.name) { if (!RE.name.test(q.name)) bad('name'); args.push('--name', q.name); }
  return args;
}

/** Handles /api/baat/*. Returns true if it answered. */
export async function handleBaat(url, req, res) {
  if (!url.pathname.startsWith('/api/baat/')) return false;
  if (!localOnly(req)) { send(res, 403, { error: 'baat endpoints answer on localhost only' }); return true; }
  const p = url.searchParams;
  try {
    if (req.method === 'GET' && url.pathname === '/api/baat/list') {
      send(res, 200, { dir: BUNDLE_DIR, bundles: await listBundles() });
    } else if (req.method === 'GET' && url.pathname === '/api/baat/bundle') {
      const name = p.get('name') || '';
      if (!NAME.test(name)) return send(res, 400, { error: 'Bad name' }), true;
      const body = await readFile(path.join(BUNDLE_DIR, `${name}.json`)).catch(() => null);
      if (!body) return send(res, 404, { error: `No bundle ${name}` }), true;
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
      res.end(body);
    } else if (req.method === 'GET' && url.pathname === '/api/baat/labels') {
      const name = p.get('name') || '';
      if (!NAME.test(name)) return send(res, 400, { error: 'Bad name' }), true;
      send(res, 200, await readLabels(name));
    } else if (req.method === 'POST' && url.pathname === '/api/baat/label') {
      if (!sameOriginJson(req)) return send(res, 403, { error: 'Same-origin JSON only' }), true;
      const b = await readBody(req);
      if (!NAME.test(b.name || '') || typeof b.card !== 'string' || b.card.length > 120 || !LABELS.has(b.label)) {
        return send(res, 400, { error: 'Bad label' }), true;
      }
      const labels = await readLabels(b.name);
      if (b.label) labels[b.card] = b.label; else delete labels[b.card];
      await mkdir(LABEL_DIR, { recursive: true });
      await writeFile(path.join(LABEL_DIR, `${b.name}.json`), `${JSON.stringify(labels, null, 2)}\n`, 'utf8');
      send(res, 200, { ok: true, count: Object.keys(labels).length });
    } else if (req.method === 'GET' && url.pathname === '/api/baat/options') {
      send(res, 200, await getOptions());
    } else if (req.method === 'POST' && url.pathname === '/api/baat/run') {
      if (!sameOriginJson(req)) return send(res, 403, { error: 'Same-origin JSON only' }), true;
      if (running) return send(res, 409, { error: 'A run is already in progress' }), true;
      const args = buildArgs(await readBody(req), await getOptions());
      running = true;
      try {
        const r = await runPython(args, 15 * 60 * 1000);
        if (r.code !== 0) return send(res, 500, { error: (r.err || r.out).trim().split('\n').slice(-4).join('\n') }), true;
        const last = JSON.parse(r.out.trim().split('\n').at(-1));
        send(res, 200, { bundle: last.bundle, log: r.out.trim().split('\n').slice(0, -1).join('\n') });
      } finally { running = false; }
    } else {
      send(res, 404, { error: 'Unknown baat endpoint' });
    }
  } catch (e) {
    send(res, e.status || 500, { error: e.message || 'baat error' });
  }
  return true;
}
