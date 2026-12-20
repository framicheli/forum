#!/usr/bin/env bash
# Run loadtest/chaos.js and inject one fault during its "fault" phase (Plan B7).
#
#   loadtest/chaos.sh <scenario>
#
# Scenarios:
#   provider-outage  the chat provider answers 503 to everything (CHAOS_TARGET, default anthropic).
#                    With LLM_FALLBACK_PROVIDER set to another provider this is the fallback test.
#   embed-outage     the embedding provider answers 503 (CHAOS_TARGET=openai by default here)
#   provider-slow    responses start DELAY_S late (default 30)
#   provider-stall   the stream sends one chunk, then nothing for DELAY_S (default 900)
#   provider-reset   connections are reset with no response
#   redis-down       the Redis container is stopped (cache, admission, circuit state, broker)
#   db-pressure      DB_PRESSURE_CONNS idle connections (default 80) hold Postgres slots
#
# Provider scenarios need the chaos proxy in the request path: `docker compose --profile chaos
# up -d chaos-proxy` and, in .env, ANTHROPIC_BASE_URL=http://chaos-proxy:8080/anthropic and/or
# OPENAI_BASE_URL=http://chaos-proxy:8080/openai/v1 (then `docker compose up -d web worker`).
#
# Env: BASE_URL (required), KEYS_FILE (required, from `loadtest_keys create`), INSECURE=1 for a
# self-signed domain, RATE, BEFORE_S, FAULT_S, GRACE_S, AFTER_S, REQUEST_DEADLINE_S, RESULTS_DIR,
# CHAOS_URL (default http://127.0.0.1:8099/_chaos), K6_IMAGE, K6_NET.
set -euo pipefail

SCENARIO=${1:?usage: loadtest/chaos.sh <scenario> (see the header of this file)}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${BASE_URL:?set BASE_URL, e.g. https://api.example.com}"
: "${KEYS_FILE:?set KEYS_FILE to the file written by loadtest_keys create}"
KEYS_FILE=$(realpath "$KEYS_FILE")
RESULTS_DIR=$(realpath -m "${RESULTS_DIR:-$ROOT/loadtest/results}")
CHAOS_URL=${CHAOS_URL:-http://127.0.0.1:8099/_chaos}
K6_IMAGE=${K6_IMAGE:?set K6_IMAGE (the justfile passes its pinned image)}
K6_NET=${K6_NET---network host}
BEFORE_S=${BEFORE_S:-60}
FAULT_S=${FAULT_S:-120}
DELAY_S=${DELAY_S:-}
DB_PRESSURE_CONNS=${DB_PRESSURE_CONNS:-80}
mkdir -p "$RESULTS_DIR"

chaos() { curl -fsS -X POST "$CHAOS_URL" -H 'Content-Type: application/json' -d "$1" >/dev/null; }

case "$SCENARIO" in
  provider-outage)
    TARGET=${CHAOS_TARGET:-anthropic}
    inject() { chaos "{\"target\":\"$TARGET\",\"mode\":\"error\",\"status\":503}"; }
    clear_fault() { chaos '{"target":"*","mode":"ok"}'; } ;;
  embed-outage)
    TARGET=${CHAOS_TARGET:-openai}
    inject() { chaos "{\"target\":\"$TARGET\",\"mode\":\"error\",\"status\":503}"; }
    clear_fault() { chaos '{"target":"*","mode":"ok"}'; } ;;
  provider-slow)
    inject() { chaos "{\"target\":\"${CHAOS_TARGET:-*}\",\"mode\":\"slow\",\"delay_s\":${DELAY_S:-30}}"; }
    clear_fault() { chaos '{"target":"*","mode":"ok"}'; } ;;
  provider-stall)
    inject() { chaos "{\"target\":\"${CHAOS_TARGET:-*}\",\"mode\":\"stall\",\"delay_s\":${DELAY_S:-900}}"; }
    clear_fault() { chaos '{"target":"*","mode":"ok"}'; } ;;
  provider-reset)
    inject() { chaos "{\"target\":\"${CHAOS_TARGET:-*}\",\"mode\":\"reset\"}"; }
    clear_fault() { chaos '{"target":"*","mode":"ok"}'; } ;;
  redis-down)
    inject() { docker compose stop redis >/dev/null; }
    clear_fault() { docker compose start redis >/dev/null; } ;;
  db-pressure)
    # Each psql holds one slot in pg_sleep. client_connection_check_interval makes its backend
    # exit as soon as the client is killed, so clearing needs no database connection (there may
    # be no free slot left) and touches only these sessions, recorded by PID.
    inject() {
      docker compose exec -d -T db sh -c "rm -f /tmp/chaos-pressure.pids; \
        for i in \$(seq $DB_PRESSURE_CONNS); do \
          psql -U rag -d rag -qc \"SET client_connection_check_interval = '1s'; \
            SELECT pg_sleep(86400) /* chaos-pressure */\" >/dev/null 2>&1 & \
          echo \$! >> /tmp/chaos-pressure.pids; \
        done; wait"
    }
    clear_fault() {
      docker compose exec -T db sh -c \
        'test ! -f /tmp/chaos-pressure.pids || kill $(cat /tmp/chaos-pressure.pids) 2>/dev/null; \
         rm -f /tmp/chaos-pressure.pids; true'
    } ;;
  *) echo "unknown scenario: $SCENARIO" >&2; exit 2 ;;
esac

if [[ $SCENARIO == provider-* || $SCENARIO == embed-outage ]]; then
  curl -fsS "$CHAOS_URL" >/dev/null || {
    echo "chaos proxy not reachable at $CHAOS_URL (docker compose --profile chaos up -d chaos-proxy)" >&2
    exit 1
  }
fi

injected=0
# shellcheck disable=SC2329  # invoked by the trap below
cleanup() { if [[ $injected == 1 ]]; then clear_fault || echo "WARNING: clearing the fault failed" >&2; fi; }
trap cleanup EXIT INT TERM

echo "chaos: $SCENARIO; fault from ${BEFORE_S}s to $((BEFORE_S + FAULT_S))s"
# shellcheck disable=SC2086  # K6_NET is deliberately word-split (empty or "--network host")
docker run --rm $K6_NET --user "$(id -u):$(id -g)" \
  -v "$ROOT/loadtest:/scripts:ro" -v "$ROOT/eval:/eval:ro" \
  -v "$(dirname "$KEYS_FILE"):/keys:ro" -v "$RESULTS_DIR:/results" \
  -e BASE_URL -e INSECURE -e RATE -e BEFORE_S -e FAULT_S -e GRACE_S -e AFTER_S \
  -e REQUEST_DEADLINE_S -e STREAM_RATIO -e SLO_ERROR_RATE -e MAX_VUS \
  -e "KEYS_FILE=/keys/$(basename "$KEYS_FILE")" -e "SCENARIO=$SCENARIO" \
  "$K6_IMAGE" run --quiet /scripts/chaos.js &
k6=$!

sleep "$BEFORE_S"
echo "chaos: injecting $SCENARIO"
injected=1
inject
sleep "$FAULT_S"
echo "chaos: clearing $SCENARIO"
clear_fault
injected=0

status=0
wait "$k6" || status=$?
echo "chaos: k6 exited $status (0 = pass; results in $RESULTS_DIR)"
exit "$status"
