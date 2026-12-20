// Steady load while loadtest/chaos.sh injects one fault (Plan B7 failure testing).
// Phases by elapsed time: before (BEFORE_S) | fault (FAULT_S) | grace (GRACE_S, not judged) | after.
// Pass criteria:
//   - never: HTTP 500 / internal_error / an unknown error code / a request outliving the deadline
//     (bounded degradation, no hangs);
//   - before: under 5% failures (the baseline is healthy, otherwise the run proves nothing);
//   - after: at most SLO_ERROR_RATE failures (the service recovered by itself).
// Failures during the fault are expected and reported by code, not judged.
import http from 'k6/http';
import exec from 'k6/execution';
import { Counter, Rate, Trend } from 'k6/metrics';

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';
const RATE = Number(__ENV.RATE || 12); // queries per minute: about half the measured ceiling
const BEFORE_S = Number(__ENV.BEFORE_S || 60);
const FAULT_S = Number(__ENV.FAULT_S || 120);
const GRACE_S = Number(__ENV.GRACE_S || 45); // circuit cooldown + in-flight requests draining
const AFTER_S = Number(__ENV.AFTER_S || 120);
const DEADLINE_S = Number(__ENV.REQUEST_DEADLINE_S || 180); // RAG_REQUEST_DEADLINE_SECONDS
const STREAM_RATIO = Number(__ENV.STREAM_RATIO || 0.3);
const SLO_ERROR_RATE = Number(__ENV.SLO_ERROR_RATE || 0.01);
const SCENARIO = __ENV.SCENARIO || 'unnamed';
const RESULTS_DIR = __ENV.RESULTS_DIR || '/results';

// Structured codes the API documents for degraded operation (README, docs/runbooks/operations.md).
const EXPECTED = new Set([
  'query_overloaded',
  'provider_overloaded',
  'provider_circuit_open',
  'model_provider_unavailable',
  'request_deadline_exceeded',
  'budget_unavailable',
  'database_unavailable',
  'quota_exceeded',
]);

const KEYS = open(__ENV.KEYS_FILE || '/keys/keys.txt').split('\n').map((k) => k.trim()).filter(Boolean);
const QUESTIONS = open(__ENV.QUESTIONS_FILE || '/eval/questions.jsonl')
  .split('\n')
  .filter((l) => l.trim())
  .map((l) => JSON.parse(l));

const CODES = [
  'query_overloaded', 'provider_overloaded', 'provider_circuit_open', 'model_provider_unavailable',
  'provider_misconfigured', 'request_deadline_exceeded', 'quota_exceeded', 'budget_unavailable',
  'database_unavailable',
  'internal_error', 'stream_error', 'throttled', 'connection_error', 'http_500', 'http_502',
  'http_503', 'http_504', 'other',
];
// k6 reports tagged counts only for declared sub-metrics, so every failure maps to a fixed bucket.
function bucket(status, code) {
  if (status === 0) return 'connection_error';
  if (status === 429 && (!code || code === 'http_429')) return 'throttled'; // DRF rate limit
  return CODES.includes(code) ? code : 'other';
}

const PHASES = ['before', 'fault', 'grace', 'after'];
const requests = new Counter('c_requests');
const failed = new Rate('c_failed');
const unexpected = new Counter('c_unexpected');
const latency = new Trend('c_latency', true);
const codes = new Counter('c_codes');
const aborted = new Rate('c_aborted');

const thresholds = {
  c_unexpected: ['count<1'],
  'c_failed{phase:before}': ['rate<0.05'],
  'c_failed{phase:after}': [`rate<=${SLO_ERROR_RATE}`],
};
for (const c of [...CODES, 'past_deadline']) thresholds[`c_unexpected{code:${c}}`] = ['count>=0'];
for (const p of PHASES) {
  for (const c of CODES) thresholds[`c_codes{phase:${p},code:${c}}`] = ['count>=0'];
  thresholds[`c_failed{phase:${p}}`] = thresholds[`c_failed{phase:${p}}`] || ['rate>=0'];
  thresholds[`c_requests{phase:${p}}`] = [p === 'grace' ? 'count>=0' : 'count>0'];
  thresholds[`c_latency{phase:${p}}`] = [`max<=${DEADLINE_S * 1000}`];
  thresholds[`c_aborted{phase:${p}}`] = ['rate>=0'];
}

export const options = {
  scenarios: {
    steady: {
      executor: 'constant-arrival-rate',
      rate: RATE,
      timeUnit: '1m',
      duration: `${BEFORE_S + FAULT_S + GRACE_S + AFTER_S}s`,
      preAllocatedVUs: 20,
      maxVUs: Number(__ENV.MAX_VUS || 200),
    },
  },
  thresholds,
  insecureSkipTLSVerify: __ENV.INSECURE === '1',
  summaryTrendStats: ['med', 'p(95)', 'max'],
};

function phase() {
  const t = (Date.now() - exec.scenario.startTime) / 1000;
  if (t < BEFORE_S) return 'before';
  if (t < BEFORE_S + FAULT_S) return 'fault';
  if (t < BEFORE_S + FAULT_S + GRACE_S) return 'grace';
  return 'after';
}

export default function () {
  const p = phase(); // when the request was sent: that is the condition it ran into
  const q = QUESTIONS[Math.floor(Math.random() * QUESTIONS.length)];
  const key = KEYS[(exec.vu.idInTest + exec.vu.iterationInScenario) % KEYS.length];
  const stream = Math.random() < STREAM_RATIO;
  const res = http.post(
    `${BASE_URL}/api/query/`,
    JSON.stringify({ question: q.question, collections: [q.collection], stream }),
    {
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${key}` },
      timeout: `${DEADLINE_S + 60}s`,
      tags: { phase: p },
    },
  );
  let code = '';
  if (res.status === 0) code = 'connection_error';
  else if (res.status === 500) code = 'http_500';
  else if (res.status !== 200) {
    try {
      code = res.json('error.code') || `http_${res.status}`;
    } catch (_) {
      code = `http_${res.status}`;
    }
  } else if (stream && typeof res.body === 'string' && res.body.includes('event: error')) {
    const m = /event: error\ndata: (.*)/.exec(res.body);
    code = m ? JSON.parse(m[1]).code || 'stream_error' : 'stream_error';
  }
  if (code) code = bucket(res.status, code);
  const tags = { phase: p };
  requests.add(1, tags);
  failed.add(code !== '', tags);
  latency.add(res.timings.duration, tags);
  if (code) codes.add(1, { phase: p, code });
  if (res.status === 200 && !stream) aborted.add(res.json('usage.aborted') === true, tags);
  const tooSlow = res.timings.duration > DEADLINE_S * 1000;
  if ((code && !EXPECTED.has(code)) || tooSlow) {
    unexpected.add(1, { code: tooSlow ? 'past_deadline' : code });
  }
}

const val = (data, name, field) => {
  const m = data.metrics[name];
  return m && m.values[field] !== undefined ? m.values[field] : null;
};

export function handleSummary(data) {
  const byPhase = {};
  for (const p of PHASES) {
    byPhase[p] = {
      requests: val(data, `c_requests{phase:${p}}`, 'count') || 0,
      failure_rate: val(data, `c_failed{phase:${p}}`, 'rate'),
      p95_ms: val(data, `c_latency{phase:${p}}`, 'p(95)'),
      max_ms: val(data, `c_latency{phase:${p}}`, 'max'),
      aborted_rate: val(data, `c_aborted{phase:${p}}`, 'rate'),
      codes: {},
    };
  }
  const unexpectedCodes = {};
  for (const c of [...CODES, 'past_deadline']) {
    const n = val(data, `c_unexpected{code:${c}}`, 'count');
    if (n) unexpectedCodes[c] = n;
  }
  for (const p of PHASES) {
    for (const c of CODES) {
      const n = val(data, `c_codes{phase:${p},code:${c}}`, 'count');
      if (n) byPhase[p].codes[c] = n;
    }
  }
  const failedThresholds = Object.entries(data.metrics)
    .filter(([, m]) => m.thresholds && Object.values(m.thresholds).some((t) => !t.ok))
    .map(([name]) => name);
  for (const p of ['before', 'fault', 'after']) {
    const name = `c_requests{phase:${p}}`;
    if (!byPhase[p].requests && !failedThresholds.includes(name)) failedThresholds.push(name);
  }
  const result = {
    scenario: SCENARIO,
    finished_at: new Date().toISOString(),
    rate_per_min: RATE,
    phases_s: { before: BEFORE_S, fault: FAULT_S, grace: GRACE_S, after: AFTER_S },
    passed: failedThresholds.length === 0,
    failed_checks: failedThresholds,
    unexpected_total: val(data, 'c_unexpected', 'count') || 0,
    unexpected_codes: unexpectedCodes,
    by_phase: byPhase,
  };
  const pct = (v) => (v === null ? '-' : `${(v * 100).toFixed(1)}%`);
  const ms = (v) => (v === null ? '-' : `${Math.round(v)}`);
  const lines = [
    `chaos scenario: ${SCENARIO} at ${RATE}/min -> ${result.passed ? 'PASS' : 'FAIL'}`,
    'phase   failures   p95 ms   max ms  aborted  codes',
    ...PHASES.map((p) => {
      const r = byPhase[p];
      return `${p.padEnd(6)}  ${pct(r.failure_rate).padStart(8)}  ${ms(r.p95_ms).padStart(7)}  ${ms(r.max_ms).padStart(7)}  ${pct(r.aborted_rate).padStart(7)}  ${JSON.stringify(r.codes)}`;
    }),
    `unexpected (500s, unknown codes, past deadline): ${result.unexpected_total} ${JSON.stringify(unexpectedCodes)}`,
    ...(failedThresholds.length ? [`failed checks: ${failedThresholds.join(', ')}`] : []),
  ];
  const stamp = result.finished_at.replace(/[:.]/g, '-');
  return {
    stdout: lines.join('\n') + '\n',
    [`${RESULTS_DIR}/chaos-${SCENARIO}-${stamp}.json`]: JSON.stringify(result, null, 2),
  };
}
