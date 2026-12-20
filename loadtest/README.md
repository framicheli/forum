# Load test and SLO

Two kinds of test live here:

- **Real providers (the release gate, Plan B7):** `ceiling.js` (step the rate up until the SLO
  breaks), `chaos.sh` + `chaos.js` (steady load with one injected fault), `just loadtest-report`
  (server-side breakdown) and capped throwaway keys from `manage.py loadtest_keys`. Run only
  against an isolated deployment with an approved provider budget.
- **Fake providers (service overhead only):** `query.js`, described below.

`query.js` is a k6 script against `POST /api/query/`. It runs with the **fake** LLM and embedding
providers, so it measures the service's own overhead (auth, throttling, retrieval SQL, prompt
building, query log, metrics), not model latency.

Scenarios (2 min each, in parallel):

- `query`: 20 VUs, non-streaming, a mix of Italian and English questions. Checks status 200 and a
  `request_id` in the body.
- `stream`: 5 VUs, `stream: true`. Checks the `done` event arrives. Its latency is reported, not gated.

**SLO (thresholds):** `http_req_failed < 1%` and `p(95) < 300 ms` on the `query` scenario. The run also fails unless `checks` (status, `request_id`, stream `done`) and `answered` (the query was answered, not refused, so generation ran) are both above 99%.

## Run it

The server under test must use fake providers and a key with no budget; the default throttle
(30/min per key) would reject a 20-VU test, and fake cosine scores are arbitrary, so
`RAG_MIN_SCORE` must be low or every query is refused and generation is skipped.

```sh
just loadtest-setup      # (re)creates DB rag_loadtest in the compose Postgres: migrate, seed Codice civile
                         # with fake embeddings, create key "loadtest" (printed once)

DATABASE_URL=postgres://rag:rag@localhost:5432/rag_loadtest \
LLM_PROVIDER=fake EMBEDDING_PROVIDER=fake RAG_MIN_SCORE=-1 RAG_QUERY_RATE=100000/min \
CACHE_URL=redis://localhost:6379/15 REDIS_URL=redis://localhost:6379/15 PROMETHEUS_MULTIPROC_DIR=$(mktemp -d) \
DJANGO_DEBUG=false DJANGO_SECRET_KEY=any-long-random-string DJANGO_ALLOWED_HOSTS='*' \
DJANGO_SECURE_SSL_REDIRECT=false \
  uv run gunicorn -c config/gunicorn.conf.py -b 0.0.0.0:8765 config.wsgi

# Linux (k6 shares the host network):
BASE_URL=http://localhost:8765 API_KEY=<key> just loadtest
# Docker Desktop (macOS): --network host is unreliable, reach the host by name instead:
BASE_URL=http://host.docker.internal:8765 K6_NET= API_KEY=<key> just loadtest

just loadtest-teardown   # DROP DATABASE rag_loadtest; then stop gunicorn
```

Without `API_KEY`, `just loadtest` warns and uses the first `RAG_API_KEYS` value from `.env` (only valid on
a server that still honours it). The k6 image is pinned by tag and digest in the justfile.
Against the reference VM, start the stack with the fake-provider settings above in its
environment, point `BASE_URL` at it and run k6 from a different machine.

## Local rate sweep, 2026-12-19 (not release evidence)

Candidate `9a7bd7c`, Apple M1 Max 64 GB, Gunicorn 3 × 8, disposable PostgreSQL 17/pgvector
and Redis 7. Historical mixed corpus (6,615 chunks), not the current legal corpus.
Fake chat and embeddings, no reranker, `RAG_MIN_SCORE=-1` only in the test environment.
40 rotating read keys, normal limits (30/min per key, four shared LLM slots). No provider calls.

Docker k6 1.4.2 → `host.docker.internal`, 11:16–11:26 UTC. Two `ceiling.js` runs
(start/step/stages 30/30/6 and 240/60/2), 60 s holds after 15 s ramps, random public
regression questions, 30% stream probability. Error limit 1%. Latencies in ms for successful
requests; TTFB is not answer text. Ramps excluded.

| Target and attempted/min | Connection errors | Non-stream p95 | Stream TTFB p95 |
|---:|---:|---:|---:|
| 30 | 0 | 154 | 183 |
| 60 | 0 | 132 | 130 |
| 90 | 4 | 130 | 129 |
| 120 | 2 | 131 | 124 |
| 150 | 0 | 131 | 125 |
| 180 | 4 | 134 | 137 |
| 240 | 0 | 144 | 141 |
| 300 | 10 | 138 | 136 |

20/1,170 dial timeouts, zero dropped iterations. The first failing stage was 90/min;
passing higher stages do not raise the contiguous passing rate above 60/min. Including
ramps, all 1,415 requests logged by the application completed with fake answers.

Separate Python loopback check, 11:27–11:29 UTC: 60 s per rate, evenly spaced launches,
shuffled full passes over the same questions, 30% streaming. Monotonic request start to
first nonblank SSE delta and done event, nearest-rank p95. All 300 requests matched server
logs, no errors, refusals, truncations or aborts.

| Attempted/min | Non-stream n / p95 ms | Stream n / first text p95 ms / done p95 ms |
|---:|---:|---:|
| 120 | 84 / 182 | 36 / 169 / 178 |
| 180 | 126 / 172 | 54 / 159 / 177 |

The client and network path both changed. The timeout cause is unresolved. Neither short
run measures hosted-model latency, sustainable throughput, or production headroom.

## Generation deadline

`RAG_GENERATION_DEADLINE_SECONDS` (default 120) bounds one generation, streamed or not (the
generate node always streams from the model). It is checked between deltas; once exceeded, the
node stops reading the model and the answer so far is returned with `aborted: true` (`truncated` still means max_tokens only), with the usual citation post-processing, and the
query is logged `aborted`, with estimated token usage. A model that goes completely silent
is still bounded only by the provider's per-read timeout.
