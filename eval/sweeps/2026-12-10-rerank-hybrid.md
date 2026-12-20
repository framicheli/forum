# Reranker on/off and full-text rerank candidates, 2026-12-10

Historical legal slices of a local `manage.py evaluate --retrieval-only --k 5` run.
These are not a fresh evaluation of the current set.
Setup:
- `bge-m3` embeddings through native Ollama.
- `CHUNKER_VERSION` 8 (footnote markers and leaked editorial notes stripped).
- Normattiva Codici of 2026-12-09.
- `bge-reranker-v2-m3` behind a local TEI-compatible shim (sentence-transformers on MPS), because
  the TEI CPU image is amd64-only.

No LLM calls were made.

## Results

Per slice, as recall@5 / MRR@10:

| Slice (n) | Reranker off | Reranker on |
|---|---|---|
| Explicit article refs (11) | 1.00 / 1.000 | 1.00 / 1.000 |
| Paraphrases (29) | 1.00 / 0.977 | 1.00 / 0.905 |
| Codice civile (10) | 1.00 / 1.000 | 1.00 / 0.875 |
| Codice penale (6) | 1.00 / 1.000 | 1.00 / 0.917 |
| Codice di procedura civile (6) | 1.00 / 1.000 | 1.00 / 1.000 |
| Privacy (5) | 1.00 / 1.000 | 1.00 / 1.000 |
| CAD (4) | 1.00 / 0.833 | 1.00 / 0.875 |
| Codice della strada (5) | 1.00 / 1.000 | 1.00 / 0.900 |
| Codice del consumo (4) | 1.00 / 1.000 | 1.00 / 1.000 |

## Decision

**Rule:** the configuration with the highest MRR@10 wins, provided its recall@5 is not below the
"off" baseline. Ties go to fewer moving parts.

- **Reranker stays off.** MRR falls on the c.c., c.p. and strada slices. On this
  set, `bge-m3` alone already places the expected article first for nearly every legal question,
  so the cross-encoder can only reshuffle it.
- **`RAG_TEXT_RERANK_CANDIDATES` stays 0.** Values of 5, 10 and 20 change nothing on this set:
  every expected article is already among the vector candidates, so the full-text extras never
  matter. The setting remains for corpora or questions where lexical-only hits exist. Re-run this
  sweep when the golden set grows. Article numbers, defined terms and Latin phrases are where those
  hits would come from.
- Recalibrate `RAG_MIN_SCORE` on the legal-only set before release.

Since the reranker stays off by default, the nightly workflow gets no reranker job.

The legal subset has 40 answerable questions. One question moves recall by 0.025.

## Reproduce

```bash
export OLLAMA_BASE_URL=http://localhost:11434
uv run python manage.py evaluate --retrieval-only --k 5 --out off.json
for M in 0 5 10 20; do
  RERANK_PROVIDER=tei RERANK_URL=http://localhost:18080 RERANK_TIMEOUT_SECONDS=120 \
  RAG_TEXT_RERANK_CANDIDATES=$M uv run python manage.py evaluate --retrieval-only --k 5 --out on-$M.json
done
G=$(python3 -c "print(','.join(f'{x/100:.2f}' for x in range(40,71)))")
uv run python manage.py evaluate --retrieval-only --k 5 --sweep-min-score --sweep-grid $G
```
