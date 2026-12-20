// k6 load test for POST /api/query/. Run it against a server using fake LLM/embedding providers
// (see loadtest/README.md): it measures service overhead, not model latency.
import http from 'k6/http';
import { check } from 'k6';
import { Rate } from 'k6/metrics';

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';
const API_KEY = __ENV.API_KEY || '';
const COLLECTION = __ENV.COLLECTION || 'codici';
const DURATION = __ENV.DURATION || '2m';

export const options = {
  scenarios: {
    query: { executor: 'constant-vus', vus: 20, duration: DURATION, exec: 'query' },
    // Reported, not gated: a streamed request lasts as long as its answer.
    stream: { executor: 'constant-vus', vus: 5, duration: DURATION, exec: 'stream' },
  },
  summaryTrendStats: ['avg', 'min', 'med', 'p(90)', 'p(95)', 'p(99)', 'max'],
  thresholds: {
    http_req_failed: ['rate<0.01'],
    checks: ['rate>0.99'], // status, request_id and the stream `done` event
    answered: ['rate>0.99'], // a run where every query is refused measures nothing
    'http_req_duration{scenario:query}': ['p(95)<300'],
    'http_req_duration{scenario:stream}': ['max>=0'], // always true: only prints the stream numbers
  },
};

const QUESTIONS = [
  'Quando si può chiedere la risoluzione di un contratto?',
  'What does Article 2043 of the Italian Civil Code say about damages?',
  'Come si acquista la proprietà per usucapione?',
  'Quali sono i requisiti essenziali del contratto?',
  'What is the ordinary limitation period under the Italian Civil Code?',
  'Chi deve provare i fatti su cui si fonda un diritto?',
];

const answered = new Rate('answered'); // informational: a refusal skips generation

function post(body) {
  return http.post(`${BASE_URL}/api/query/`, JSON.stringify({ ...body, collections: [COLLECTION] }), {
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${API_KEY}` },
  });
}

const pick = () => QUESTIONS[Math.floor(Math.random() * QUESTIONS.length)];

export function query() {
  const res = post({ question: pick() });
  check(res, {
    'status 200': (r) => r.status === 200,
    'has request_id': (r) => r.status === 200 && !!r.json('request_id'),
  });
  if (res.status === 200) answered.add(res.json('found') === true);
}

export function stream() {
  const res = post({ question: pick(), stream: true });
  check(res, {
    'stream status 200': (r) => r.status === 200,
    'stream done event': (r) => typeof r.body === 'string' && r.body.includes('event: done'),
  });
}
