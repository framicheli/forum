# Forum

Ask Forum a question about Italian law in Italian or English. It cites the articles it uses
and links to them on normattiva.it.

> **NOT LEGAL ADVICE.** A language model generates answers from Normattiva's unofficial texts.
> Only the text published in the Gazzetta Ufficiale is authentic.

## Quick start

Install Docker and [just](https://github.com/casey/just). On macOS, you can install just with
`brew install just`. Run `just` on its own to list the available recipes.

```bash
just up        # copies .env.example to .env, then docker compose up --build
just status    # watch ingestion
```

The default setup runs the models locally, so you don't need a hosted provider's API key.
Docker starts PostgreSQL with pgvector, Redis, the API, a Celery worker and Ollama. On the
first run, Ollama downloads `bge-m3` for embeddings and `llama3.2:3b` for answers. The
`seed` job downloads the Italian codes, queues them for indexing and exits.

When `just up` creates `.env`, it also generates a local API key. The database migrations
import that key once during setup.

When the default codes are ready, try asking about the Codice civile:

```bash
just ask "What does art. 1453 c.c. say?"
```

This excerpt comes from a local API test with a scripted model and a small set of documents.
The citation number in the answer matches the chunk ID in the response. The wording, chunk IDs
and dates will vary when you run it locally.

```json
{
    "answer": "The other party can choose between performance and termination (Codice civile, art. 1453) [3].",
    "found": true,
    "grounded": true,
    "grounding_policy": "retry",
    "policy_refused": false,
    "citations": [
        {
            "chunk_id": 3,
            "title": "Codice civile",
            "section": "CODICE CIVILE > Art. 1453 (Risolubilita' del contratto per inadempimento)",
            "url": "https://www.normattiva.it/uri-res/N2Ls?urn:nir:stato:regio.decreto:1942-03-16;262:2~art1453",
            "valid_as_of": "2026-11-11"
        }
    ]
}
```

**Faster local models on a Mac.** Ollama runs on the CPU inside Docker. To use your Mac's GPU
through Metal, install [Ollama](https://ollama.com) directly on your Mac. Comment out
`COMPOSE_PROFILES` in `.env` and add `OLLAMA_BASE_URL=http://host.docker.internal:11434`.
Run `ollama pull bge-m3` on your Mac and make sure the chat model is installed there too.

**Hosted models.** The small local model is fine for trying Forum. For better answers on
Italian legal texts, remove `COMPOSE_PROFILES=ollama` from `.env` and configure hosted providers.
For example, set `LLM_PROVIDER=anthropic` and `EMBEDDING_PROVIDER=openai`, then add both API keys.

To configure a fallback chat model, set both `LLM_FALLBACK_PROVIDER` and `LLM_FALLBACK_MODEL`.
If you set only one, Forum won't start.

**Reranking.** To run the reranker alongside Ollama, set `COMPOSE_PROFILES=ollama,rerank` and
`RERANK_PROVIDER=tei` in `.env`. The `reranker` service uses Hugging Face Text Embeddings
Inference (TEI) to serve `BAAI/bge-reranker-v2-m3`. It caches the model (about 2.2 GB) in the
`reranker` volume.

The pinned CPU image supports only linux/amd64. Emulation is too slow on Apple silicon and
other ARM hosts. Use an amd64 VM or a GPU build, or point `RERANK_URL` at a TEI server
running elsewhere.

## Corpus

Normattiva's open data API provides the "Codici" collection as a single ZIP file containing
40 Italian codes. Forum uses the _vigente_ version (the text currently in force). Each Akoma
Ntoso XML filename includes the date the text was in force. You don't need an API key to
download the collection.

Forum indexes these seven codes by default:

| Slug      | Code                                               |
| --------- | -------------------------------------------------- |
| `cc`      | Codice civile (with the _preleggi_)                |
| `cp`      | Codice penale                                      |
| `cpc`     | Codice di procedura civile                         |
| `consumo` | Codice del consumo                                 |
| `privacy` | Codice in materia di protezione dei dati personali |
| `cad`     | Codice dell'amministrazione digitale               |
| `strada`  | Nuovo codice della strada                          |

```bash
uv run python manage.py seed_normattiva                 # the default codes
uv run python manage.py seed_normattiva --codes cc,cp   # a subset
uv run python manage.py seed_normattiva --all           # all 40 codes
```

Verify the initial inventory independently. On the first import, Forum has no published
corpus to compare it with.

On subsequent managed updates, Forum compares the article numbers under each heading with
the published version. If an article disappears without an explanation, Forum blocks the
import even if the total article count stays the same. Before retrying, check the source
for missing attachments, renumbered articles or an explicit repeal.

### Costituzione Italiana

The Codici ZIP doesn't include the Italian Constitution. The
[Normattiva Open Data API](https://dati.normattiva.it/) returns one entry at a time for
[the act](https://www.normattiva.it/uri-res/N2Ls?urn:nir:stato:costituzione:1947-12-27).
A full check makes 157 sequential requests: 139 for article positions and 18 for transitional
and final provisions. Reviewing the text requires no paid embedding calls.

First, confirm that automated access is permitted, check the reuse terms and verify the
official consolidated inventory. Then prepare a snapshot for review **outside the repository**.
From the project directory, set `REVIEW_DIR` to a private directory, save the snapshot there
and print its checksum:

```bash
export REVIEW_DIR=$(mktemp -d)
uv run python manage.py shell -c '
import hashlib, os, httpx
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from documents.constitution import fetch_constitution, snapshot
with httpx.Client() as client:
    data = snapshot(*fetch_constitution(client, datetime.now(ZoneInfo("Europe/Rome")).date()))
Path(os.environ["REVIEW_DIR"], "cost.json").write_bytes(data)
print(hashlib.sha256(data).hexdigest())'
```

## API

By default, every API request needs an `Authorization: Bearer <key>` header. The API returns
`401` if the key is missing, unknown or revoked.

Forum stores a SHA-256 hash and a short prefix in the database, never the full key. Manage
keys with `manage.py apikey`. In Docker, use `docker compose run --rm web python manage.py apikey ...`.

```bash
python manage.py apikey create --name acme --read codici,uploads --write uploads [--budget 2000000]
python manage.py apikey list               # prefix, name, status, grants, last use; never key material
python manage.py apikey revoke <prefix>    # 4+ chars, or the exact name; ambiguous lists matches
python manage.py apikey revoke -- -abcd    # `--` first when the prefix starts with "-" (legacy env-imported keys)
```

### Legal grounding policy

The `codici` collection defaults to `retry`. Both `refuse` and `retry` reject truncated
answers and require a valid citation in every substantive paragraph and list item. If the
first answer fails these checks, `retry` gives the model one more attempt.

With `stream: true`, both policies wait for validation before sending any answer text.
An accepted answer uses the final chunk IDs. If Forum refuses to answer, it sends only the
`done` event. With `warn`, the model's text streams as it arrives, with temporary citation
numbers.

Use the `done` event as the final result. The `grounded` flag tells you whether the answer
includes valid citations. It doesn't establish that the answer is legally correct.

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion [Ingestion · Celery worker]
    A[POST /api/documents/ or seed] -->|row: queued| B[(Redis queue)]
    B --> C{fingerprint changed?}
    C -- no --> R[ready, skip]
    C -- yes --> D[parse → one section per article / heading]
    D --> E[chunk, overlap]
    E --> F[embed in batches, retry + backoff]
    F --> G[swap chunks in one transaction]
  end
  subgraph Query [Query · LangGraph]
    Q[POST /api/query/] --> H[embed query] --> I[pgvector HNSW + explicit article lookup]
    I --> J{Named article or sufficient evidence?}
    J -- no --> K[refuse: not in the documents]
    J -- yes --> L[LLM with chunks as untrusted data] --> M[validate citations]
  end
  G --> DB[(PostgreSQL + pgvector)]
  I --> DB
```

By default, both full-text fusion and reranking are off. Set `RAG_TEXT_WEIGHT` above zero
to combine full-text and vector search results.

## Development

```bash
uv sync --locked                          # Local Python 3.15; Docker uses 3.13
docker compose up -d db redis             # or any Postgres with pgvector
uv run python manage.py migrate
uv run pytest                             # real Postgres, models faked
just lint                                 # ruff + mypy --strict
```

To index the Codice civile without Celery or a model server, run ingestion synchronously
with deterministic, hash-based embeddings:

```bash
EMBEDDING_PROVIDER=fake uv run python manage.py seed_normattiva --codes cc --sync
```

Use the golden set (`eval/questions.jsonl`) to evaluate retrieval and answers with your
configured providers:

```bash
uv run python manage.py evaluate --retrieval-only --k 5      # recall@k, MRR@10, per-tag
uv run python manage.py evaluate --judge anthropic --judge-model <model>   # + refusal, citation, grounded, faithfulness
uv run python manage.py evaluate --sweep-min-score            # refusal-F1 for RAG_MIN_SCORE 0.20-0.80
                                       # (RAG_MIN_RERANK_SCORE 0.05-0.65 when RERANK_PROVIDER is set);
                                       # also prints answerable recall; --sweep-grid 0.01,0.02,... overrides the grid
uv run python manage.py evaluate --compare eval/baseline.json --max-drop 0.03   # exit 1 on regression
```

[CI](.github/workflows/ci.yml) runs lint, formatting, type and migration checks on Python 3.13
and 3.15. The tests use PostgreSQL with pgvector and fake models. They don't assess legal
accuracy.

The [evaluation baseline](eval/baseline.json) is provisional. Follow the
[release evaluation instructions](eval/README.md#running) for judged runs and independent review.

## Layout

```
config/       settings (12-factor, all from env), Celery app
documents/    models, parsing (akn.py: Akoma Ntoso), chunking, ingestion, Celery task, API,
              Normattiva seed command (seed_normattiva)
query/        retrieval SQL, prompts, LangGraph pipeline, API
providers/    chat/embedding protocols + OpenAI, Anthropic, Ollama and fake adapters
tests/        pytest suite
```

## License

The MIT license applies to the code.
