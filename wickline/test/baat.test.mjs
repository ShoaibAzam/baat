// baat integration: the run endpoint only passes whitelisted values to baat's exporter.
import assert from 'node:assert/strict';
import { buildArgs } from '../lib/baat.mjs';

const opts = { strategies: ['multi_pattern', 'trend_finalist'], patterns: ['double top', 'flag'], risk_presets: ['basic'], timeframes: ['1d', '4h', '15m'] };
let n = 0;
const ok = (name, fn) => { fn(); n++; console.log(`  ok ${name}`); };
const bad = (q) => assert.throws(() => buildArgs(q, opts), /Invalid/);

ok('a normal request becomes a plain argument list', () => {
  const a = buildArgs({ strategy: 'trend_finalist', params: { system: 'ema150' }, symbol: 'ETHUSDT', tf: '4h', version: 'v3',
    split: 'all', start: '2024-01-01', end: '2024-06-01', patterns: 'double top,flag', ema: '50,150', zones: true }, opts);
  assert.deepEqual(a, ['--strategy', 'trend_finalist', '--param', 'system=ema150', '--symbol', 'ETHUSDT', '--tf', '4h', '--version', 'v3',
    '--split', 'all', '--start', '2024-01-01', '--end', '2024-06-01', '--pattern', 'double top,flag', '--ema', '50,150', '--zones']);
});
ok('patterns only needs no strategy', () => {
  assert.deepEqual(buildArgs({ patternsOnly: true, symbol: 'BTCUSDT', tf: '15m' }, opts), ['--patterns-only', '--symbol', 'BTCUSDT', '--tf', '15m']);
});
ok('unknown strategies, timeframes and pattern families are refused', () => {
  bad({ strategy: 'os.system', symbol: 'BTCUSDT', tf: '4h' });
  bad({ strategy: 'multi_pattern', symbol: 'BTCUSDT', tf: '3h' });
  bad({ patternsOnly: true, symbol: 'BTCUSDT', tf: '4h', patterns: 'double top,$(rm)' });
});
ok('symbols, dates, settings and names that could smuggle options are refused', () => {
  bad({ patternsOnly: true, symbol: '--out=/etc', tf: '4h' });
  bad({ patternsOnly: true, symbol: 'BTCUSDT', tf: '4h', start: '2024-01-01; rm -rf /' });
  bad({ strategy: 'multi_pattern', symbol: 'BTCUSDT', tf: '4h', params: { 'a b': '1' } });
  bad({ strategy: 'multi_pattern', symbol: 'BTCUSDT', tf: '4h', params: { system: 'x y' } });
  bad({ patternsOnly: true, symbol: 'BTCUSDT', tf: '4h', name: '../../evil' });
  bad({ strategy: 'multi_pattern', symbol: 'BTCUSDT', tf: '4h', riskPreset: 'yolo' });
});
console.log(`baat: ${n} checks passed`);
