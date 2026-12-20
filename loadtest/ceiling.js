// Capacity ceiling against REAL providers (Plan B7). The arrival rate steps up stage by stage;
// each stage is measured on its own against the SLO, and the ceiling is the highest rate whose
// stage and all lower stages pass. Production limits stay on: requests rotate over many
// load-test keys (`loadtest_keys create`), whose token budgets are the run's hard spending cap.
//
// Env (all optional): RATE_START / RATE_STEP (queries per minute, default 6 / 6), STAGES (8),
// STAGE_DURATION ('3m'), STREAM_RATIO (0.3), SLO_P95_MS (non-streamed total, 20000),
// SLO_TTFT_P95_MS (streamed time to first byte, 5000), SLO_ERROR_RATE (0.01), MAX_VUS (300),
// KEYS_FILE, QUESTIONS_FILE, RESULTS_DIR, BASE_URL.
import http from 'k6/http';
import exec from 'k6/execution';
import { Counter, Rate, Trend } from 'k6/metrics';

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';
const RATE_START = Number(__ENV.RATE_START || 6);
const RATE_STEP = Number(__ENV.RATE_STEP || 6);
const STAGES = Number(__ENV.STAGES || 8);
const STAGE_DURATION = __ENV.STAGE_DURATION || '3m';
const STREAM_RATIO = Number(__ENV.STREAM_RATIO || 0.3);
const SLO_P95_MS = Number(__ENV.SLO_P95_MS || 20000);
const SLO_TTFT_P95_MS = Number(__ENV.SLO_TTFT_P95_MS || 5000);
const SLO_ERROR_RATE = Number(__ENV.SLO_ERROR_RATE || 0.01);
const RAMP_SECONDS = 15; // between stages; excluded from every stage's numbers
const RESULTS_DIR = __ENV.RESULTS_DIR || '/results';

const seconds = (d) => {
  const m = /^(\d+)(s|m|h)$/.exec(d);
  if (!m) throw new Error(`bad duration ${d}`);
  return Number(m[1]) * { s: 1, m: 60, h: 3600 }[m[2]];
};
const HOLD = seconds(STAGE_DURATION);

const KEYS = open(__ENV.KEYS_FILE || '/keys/keys.txt').split('\n').map((k) => k.trim()).filter(Boolean);
const QUESTIONS = open(__ENV.QUESTIONS_FILE || '/eval/questions.jsonl')
  .split('\n')
  .filter((l) => l.trim())
  .map((l) => JSON.parse(l))
  .map((q) => ({ question: q.question, collection: q.collection }));
if (!KEYS.length) throw new Error('no API keys in KEYS_FILE');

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

const rates = Array.from({ length: STAGES }, (_, i) => RATE_START + i * RATE_STEP);
const stages = [];
for (const rate of rates) {
  stages.push({ target: rate, duration: `${RAMP_SECONDS}s` }, { target: rate, duration: `${HOLD}s` });
}

const latency = new Trend('q_latency', true);
const ttft = new Trend('q_ttft', true);
const failed = new Rate('q_failed');
const requests = new Counter('q_requests');
const quotaHit = new Rate('q_quota_hit');
const codes = new Counter('q_error_codes');

const thresholds = {
  // The budget cap is being hit: stop spending, the remaining stages would only measure 429s.
  q_quota_hit: [{ threshold: 'rate<0.05', abortOnFail: true, delayAbortEval: '30s' }],
};
for (const c of CODES) thresholds[`q_error_codes{code:${c}}`] = ['count>=0'];
rates.forEach((_, i) => {
  thresholds[`q_latency{stage:${i},kind:query}`] = ['max>=0'];
  thresholds[`q_ttft{stage:${i},kind:stream}`] = ['max>=0'];
  thresholds[`q_requests{stage:${i}}`] = ['count>=0'];
  // Far past the ceiling: abort instead of paying for more failures.
  thresholds[`q_failed{stage:${i}}`] = [{ threshold: 'rate<0.5', abortOnFail: true, delayAbortEval: '30s' }];
});

export const options = {
  scenarios: {
    ceiling: {
      executor: 'ramping-arrival-rate',
      startRate: rates[0],
      timeUnit: '1m',
      preAllocatedVUs: Math.min(50, Number(__ENV.MAX_VUS || 300)),
      maxVUs: Number(__ENV.MAX_VUS || 300),
      stages,
    },
  },
  thresholds,
  insecureSkipTLSVerify: __ENV.INSECURE === '1', // only for a self-signed test domain
  summaryTrendStats: ['count', 'med', 'p(95)', 'p(99)', 'max'],
};

// Which stage hold (or ramp, -1) the current moment falls in.
function currentStage() {
  const elapsed = (Date.now() - exec.scenario.startTime) / 1000;
  const slot = RAMP_SECONDS + HOLD;
  const i = Math.floor(elapsed / slot);
  if (i >= STAGES || elapsed - i * slot < RAMP_SECONDS) return -1;
  return i;
}

export default function () {
  const stage = currentStage();
  const q = QUESTIONS[Math.floor(Math.random() * QUESTIONS.length)];
  const key = KEYS[(exec.vu.idInTest + exec.vu.iterationInScenario) % KEYS.length];
  const stream = Math.random() < STREAM_RATIO;
  const kind = stream ? 'stream' : 'query';
  const res = http.post(
    `${BASE_URL}/api/query/`,
    JSON.stringify({ question: q.question, collections: [q.collection], stream }),
    {
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${key}` },
      timeout: '600s',
      tags: { kind, stage: String(stage) },
    },
  );
  let code = res.status === 200 ? '' : `http_${res.status}`;
  if (res.status !== 200) {
    try {
      code = res.json('error.code') || code;
    } catch (_) {
      /* non-JSON error body */
    }
  } else if (stream && typeof res.body === 'string' && res.body.includes('event: error')) {
    const m = /event: error\ndata: (.*)/.exec(res.body);
    code = m ? JSON.parse(m[1]).code || 'stream_error' : 'stream_error';
  }
  if (code) code = bucket(res.status, code);
  quotaHit.add(code === 'quota_exceeded');
  if (stage < 0) return; // ramps are not part of any stage's measurement
  const tags = { stage: String(stage), kind };
  requests.add(1, { stage: String(stage) });
  failed.add(code !== '', { stage: String(stage) });
  if (code) codes.add(1, { code });
  if (code) return; // latency/TTFT of successful answers only; errors are counted above
  if (stream) ttft.add(res.timings.waiting, tags);
  else latency.add(res.timings.duration, tags);
}

function stat(data, name, field) {
  const m = data.metrics[name];
  return m && m.values[field] !== undefined ? m.values[field] : null;
}

export function handleSummary(data) {
  const rows = rates.map((rate, i) => {
    const n = stat(data, `q_requests{stage:${i}}`, 'count') || 0;
    const p95 = stat(data, `q_latency{stage:${i},kind:query}`, 'p(95)');
    const tt = stat(data, `q_ttft{stage:${i},kind:stream}`, 'p(95)');
    const err = stat(data, `q_failed{stage:${i}}`, 'rate');
    const querySamples = stat(data, `q_latency{stage:${i},kind:query}`, 'count') || 0;
    const streamSamples = stat(data, `q_ttft{stage:${i},kind:stream}`, 'count') || 0;
    const pass =
      n > 0 && n * 60 >= rate * HOLD &&
      err !== null && err <= SLO_ERROR_RATE &&
      (STREAM_RATIO === 1 || (querySamples > 0 && p95 !== null && p95 <= SLO_P95_MS)) &&
      (STREAM_RATIO === 0 || (streamSamples > 0 && tt !== null && tt <= SLO_TTFT_P95_MS));
    return {
      stage: i, target_per_min: rate, achieved_qps: n / HOLD, requests: n,
      query_samples: querySamples, stream_samples: streamSamples,
      p95_ms: p95, ttft_p95_ms: tt, error_rate: err, pass,
    };
  });
  let ceiling = null;
  for (const row of rows) {
    if (!row.pass) break;
    ceiling = row.target_per_min;
  }
  // k6 reports drops across the whole run, not by hold. Never certify an under-driven run.
  const dropped = stat(data, 'dropped_iterations', 'count') || 0;
  if (dropped) ceiling = null;
  const errorCodes = {};
  for (const c of CODES) {
    const n = stat(data, `q_error_codes{code:${c}}`, 'count');
    if (n) errorCodes[c] = n;
  }
  const result = {
    finished_at: new Date().toISOString(),
    slo: { p95_ms: SLO_P95_MS, ttft_p95_ms: SLO_TTFT_P95_MS, error_rate: SLO_ERROR_RATE },
    stream_ratio: STREAM_RATIO,
    stage_seconds: HOLD,
    ceiling_per_min: ceiling,
    dropped_iterations: dropped,
    error_codes: errorCodes,
    stages: rows,
  };
  const f = (v, d = 0) => (v === null || v === undefined ? '-' : Number(v).toFixed(d));
  const lines = [
    `SLO: p95 <= ${SLO_P95_MS} ms, TTFB p95 <= ${SLO_TTFT_P95_MS} ms, errors <= ${SLO_ERROR_RATE * 100}%`,
    'stage  target/min  achieved q/s  requests   p95 ms  TTFB p95 ms  errors  SLO',
    ...rows.map(
      (r) =>
        `${String(r.stage).padStart(5)}  ${String(r.target_per_min).padStart(10)}  ${f(r.achieved_qps, 2).padStart(12)}  ` +
        `${String(r.requests).padStart(8)}  ${f(r.p95_ms).padStart(7)}  ${f(r.ttft_p95_ms).padStart(11)}  ` +
        `${r.error_rate === null ? '     -' : `${(r.error_rate * 100).toFixed(1)}%`.padStart(6)}  ${r.requests ? (r.pass ? 'pass' : 'FAIL') : '-'}`,
    ),
    `ceiling: ${dropped ? 'invalid (dropped iterations)' : ceiling === null ? 'none' : `${ceiling} queries/min`}`,
    `error codes: ${JSON.stringify(errorCodes)}  dropped iterations (client VU shortage): ${result.dropped_iterations}`,
  ];
  const stamp = result.finished_at.replace(/[:.]/g, '-');
  return {
    stdout: lines.join('\n') + '\n',
    [`${RESULTS_DIR}/ceiling-${stamp}.json`]: JSON.stringify(result, null, 2),
  };
}
