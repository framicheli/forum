// Offline k6 check with default settings and a dummy KEYS_FILE. No HTTP traffic.
import { handleSummary, options } from './chaos.js';

export function setup() {
  const metrics = {};
  for (const phase of ['before', 'fault', 'after']) {
    const requests = `c_requests{phase:${phase}}`;
    if (options.thresholds[requests][0] !== 'count>0') throw new Error(`missing ${phase} samples gate`);
    metrics[requests] = { values: { count: 10 } };
  }
  const latency = 'c_latency{phase:fault}';
  const threshold = options.thresholds[latency][0];
  if (threshold !== 'max<=180000') throw new Error(`unexpected deadline: ${threshold}`);
  function expect(label, pass) {
    const out = handleSummary({ metrics });
    const result = JSON.parse(out[Object.keys(out).find((key) => key.endsWith('.json'))]);
    if (result.passed !== pass) throw new Error(`${label}: got passed=${result.passed}`);
  }
  metrics[latency] = { values: { max: 180000 }, thresholds: { [threshold]: { ok: true } } };
  expect('exact deadline', true);
  metrics[latency] = { values: { max: 180001 }, thresholds: { [threshold]: { ok: false } } };
  expect('one ms past deadline', false);
  delete metrics[latency];
  metrics['c_requests{phase:fault}'].values.count = 0;
  expect('no fault samples', false);
  metrics['c_requests{phase:fault}'].values.count = 10;
  delete metrics['c_requests{phase:after}'];
  expect('missing recovery', false);
}

export default function () {}
