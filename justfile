# List the recipes
_default:
    @just --list

# Start the full stack (copies the .env.example file on first run)
up:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ ! -f .env ]; then
        cp .env.example .env
        echo "RAG_API_KEYS=$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')" >> .env
        echo "DJANGO_SECRET_KEY=$(python3 -c 'import secrets;print(secrets.token_urlsafe(50))')" >> .env
    fi
    docker compose up --build -d
    echo "API on https://localhost (self-signed locally: curl -k) — 'just status' to watch ingestion"

down:
    docker compose down

logs:
    docker compose logs -f web worker

# Re-queue the Italian codes, unchanged codes are skipped
seed:
    docker compose run --rm seed

# Count documents by ingestion status
status:
    docker compose exec db psql -U rag -d rag -c \
      "SELECT status, count(*), sum(chunk_count) AS chunks FROM documents_document GROUP BY status"

# Strict media+DB backup: pause writers, archive, then restart them
backup:
    #!/usr/bin/env bash
    set -euo pipefail
    trap 'docker compose start web worker beat >/dev/null' EXIT
    docker compose stop web worker beat
    docker compose run --rm --no-deps -e BACKUP_MODE=quiesced backup /backup.sh

# Online media+DB backup
backup-online:
    docker compose exec backup sh /backup.sh

# After isolated restore/migrate: just verify-restore --query '...' --collection codici
[positional-arguments]
verify-restore *args:
    docker compose run --rm web python manage.py verify_restore --require-documents "$@"

# just ask "Quando si puo' risolvere un contratto per inadempimento?"
ask question:
    @curl -sk https://localhost/api/query/ -H 'Content-Type: application/json' \
      -H "Authorization: Bearer $(grep '^RAG_API_KEYS=' .env | cut -d= -f2- | cut -d, -f1)" \
      -d "$(python3 -c 'import json,sys; print(json.dumps({"question": sys.argv[1]}))' {{ quote(question) }})" \
      | python3 -m json.tool

test:
    uv run pytest

lint:
    uv run ruff check . && uv run ruff format --check . && uv run mypy .

fmt:
    uv run ruff format . && uv run ruff check --fix .

# --- Load test (loadtest/README.md) -------------------------------------------------------------
export K6_IMAGE := "grafana/k6:1.4.2@sha256:3656673de3f30424e8ebcfa46acd9558d83b6a43612d0f668ffeac953950c6c7"
export BASE_URL := env("BASE_URL", "http://localhost:8000")
export K6_NET := env("K6_NET", "--network host")
loadtest_env := "DATABASE_URL=postgres://rag:rag@localhost:5432/rag_loadtest LLM_PROVIDER=fake EMBEDDING_PROVIDER=fake"

# k6 against BASE_URL with API_KEY
loadtest:
    #!/usr/bin/env bash
    set -euo pipefail
    # API_KEY reaches docker through the environment
    if [ -z "${API_KEY+set}" ]; then
        echo "warning: API_KEY not given, using the first RAG_API_KEYS value from .env" >&2
        export API_KEY=$(grep '^RAG_API_KEYS=' .env | cut -d= -f2- | cut -d, -f1)
    fi
    [ -n "$API_KEY" ] || { echo "API_KEY is empty: pass API_KEY=... (see loadtest/README.md)"; exit 1; }
    docker run --rm $K6_NET -i -e BASE_URL -e API_KEY -e DURATION "$K6_IMAGE" run - < loadtest/query.js

# Fresh rag_loadtest DB in the compose Postgres
loadtest-setup: loadtest-teardown
    docker compose exec -T db psql -U rag -d postgres -c "CREATE DATABASE rag_loadtest"
    {{ loadtest_env }} uv run python manage.py migrate -v0
    {{ loadtest_env }} uv run python manage.py seed_normattiva --codes cc --sync
    {{ loadtest_env }} uv run python manage.py apikey create --name loadtest --read codici

loadtest-teardown:
    docker compose exec -T db psql -U rag -d postgres -c "DROP DATABASE IF EXISTS rag_loadtest WITH (FORCE)"

# --- Real-provider capacity and failure tests ---------------
export KEYS_FILE := absolute_path(env("KEYS_FILE", "loadtest/keys.txt"))
export RESULTS_DIR := absolute_path(env("RESULTS_DIR", "loadtest/results"))

# Step the arrival rate up until the SLO breaks
loadtest-ceiling:
    @test -s "$KEYS_FILE" || { echo "KEYS_FILE $KEYS_FILE is missing: run loadtest_keys create"; exit 1; }
    @mkdir -p "$RESULTS_DIR"
    @echo "run start (for loadtest-report): $(date -u +%Y-%m-%dT%H:%M:%S)"
    docker run --rm $K6_NET --user "$(id -u):$(id -g)" -v "{{ justfile_directory() }}/loadtest:/scripts:ro" \
      -v "{{ justfile_directory() }}/eval:/eval:ro" -v "{{ parent_directory(KEYS_FILE) }}:/keys:ro" \
      -v "$RESULTS_DIR:/results" \
      -e BASE_URL -e INSECURE -e RATE_START -e RATE_STEP -e STAGES -e STAGE_DURATION \
      -e STREAM_RATIO -e SLO_P95_MS -e SLO_TTFT_P95_MS -e SLO_ERROR_RATE -e MAX_VUS \
      -e KEYS_FILE=/keys/{{ file_name(KEYS_FILE) }} "$K6_IMAGE" run --quiet /scripts/ceiling.js

# Steady load + one injected fault
loadtest-chaos scenario:
    loadtest/chaos.sh {{ quote(scenario) }}

# Server-side breakdown of a run
loadtest-report since until="":
    docker compose run --rm --no-deps web python manage.py loadtest_report --since {{ quote(since) }} \
      {{ if until != "" { "--until " + quote(until) } else { "" } }}
