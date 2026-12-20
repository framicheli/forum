// Offline k6 self-check: use default settings and a dummy KEYS_FILE. No HTTP requests.
import { handleSummary } from './ceiling.js';

function check(label, requests, queries, streams, dropped, expected) {
  const metrics = {
    'q_requests{stage:0}': { values: { count: requests } },
    'q_failed{stage:0}': { values: { rate: 0 } },
    dropped_iterations: { values: { count: dropped } },
  };
  if (queries) metrics['q_latency{stage:0,kind:query}'] = { values: { count: queries, 'p(95)': 50 } };
  if (streams) metrics['q_ttft{stage:0,kind:stream}'] = { values: { count: streams, 'p(95)': 20 } };
  const summary = handleSummary({ metrics });
  const report = JSON.parse(summary[Object.keys(summary).find((key) => key.endsWith('.json'))]);
  if (report.ceiling_per_min !== expected) throw new Error(`${label}: got ${report.ceiling_per_min}`);
}

export function setup() {
  check('full first stage', 18, 12, 6, 0, 6);
  check('under target', 17, 11, 6, 0, null);
  check('no stream samples', 18, 18, 0, 0, null);
  check('no query samples', 18, 0, 18, 0, null);
  check('dropped iterations', 18, 12, 6, 1, null);
}

export default function () {}
