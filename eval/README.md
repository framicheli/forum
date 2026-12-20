# Golden evaluation dataset

`questions.jsonl` is the fixed set of questions every retrieval change (hybrid search,
reranking, score calibration) is measured against with `manage.py evaluate`. Changing an item
changes the baseline, so edit it deliberately and re-run the baseline afterwards.

## Contents

50 items:

- 40 answerable Italian-law questions across the 7 indexed codes (collection `codici`):
  11 cite the article explicitly, 29 are paraphrases without an article number.
- 10 unanswerable questions (`answerable: false`, `expected: []`): plausible for an
  Italian-law assistant but outside the 7 codes (tax, pensions, immigration, procurement, EU
  regulations). Checked against the indexed text so that no code answers them by accident.

## Format

One JSON object per line, loaded and validated by `eval.metrics.load_questions`:

```json
{
    "id": "cc-1453-a",
    "collection": "codici",
    "question": "...",
    "answerable": true,
    "expected": [
        {
            "source_uri": "normattiva:urn:nir:stato:regio.decreto:1942-03-16;262",
            "heading_contains": "Art. 1453 ("
        }
    ],
    "tags": ["cc", "paraphrase"]
}
```

- `id` is unique: `<code>-<article>-<variant>` or `un-<topic>`.
- `collection` restricts both retrieval and answer generation to the named collection.
- `expected` lists the acceptable sources. A retrieved chunk is a hit when its `source_uri`
  equals one entry's and that entry's `heading_contains` is a substring of the chunk's
  `heading_path` (`eval.metrics.is_hit`). Several entries mean "any of these".
- `supporting` (optional, answerable items only, same shape as `expected`) lists other
  articles a correct answer may also cite, e.g. the article a rule refers to. A citation to
  one counts as correct for `citation_precision`; retrieving one is no hit for recall/MRR.
  The full eval's `answers` field lists each item's citations with `hit`, so a miss names
  the article to review.

### Choosing `heading_contains`

Normattiva heading paths look like `CODICE CIVILE > Art. 1453 (Risolubilita' del contratto
per inadempimento)`, `Codice Penale > Art. 612 bis (Atti persecutori)` or, for the
legislative decrees, `Art. 2-quinquies (Consenso del minore ...)`. Some articles have no
title (`CODICE CIVILE > Art. 143`), and a long article is split into several chunks that share
one heading. So the value is the article label followed by ` (`:

- `"Art. 1453 ("` matches article 1453 and nothing else: not `Art. 145 (`, not `Art. 14530`,
  not `Art. 1453 bis (`.
- A bare `"Art. 145"` would also match 1453, and a trailing space (`"Art. 1453 "`) would also
  match `Art. 1453 bis`.

Every expected article was checked against the local index: exactly one distinct heading in
that document matches, and its text answers the question. Avoid articles without a title for
new items, since their label can't be closed off with ` (`.

## Tags

| Tag                                                   | Meaning                                                                                                                                                                                   |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cc`, `cp`, `cpc`, `privacy`, `cad`, `cds`, `consumo` | Code that answers it: civile, penale, procedura civile, protezione dati (d.lgs. 196/2003), amministrazione digitale (d.lgs. 82/2005), strada (d.lgs. 285/1992), consumo (d.lgs. 206/2005) |
| `explicit-ref`                                        | The question names the article ("art. 2043 c.c.")                                                                                                                                         |
| `paraphrase`                                          | Plain-language question, no article number                                                                                                                                                |
| `unanswerable`                                        | Not covered by the corpus; the right answer is a refusal. Second tag is the area (`tax`, `welfare`, `labour`, `immigration`, `justice`, `public-procurement`, `eu`)                       |

`evaluate` reports recall and MRR per tag, over answerable items only.

## Running

```bash
uv run python manage.py evaluate --retrieval-only --k 5      # recall@k, MRR@10, per-tag
uv run python manage.py evaluate --judge anthropic --judge-model <model>   # + answer metrics

# Release pair (Bash). Use one candidate, fixed corpus and approved provider budget.
# For development ONLY, append --allow-provisional to the gate array before running both.
umask 077
evidence=$(mktemp -d)
gate=(--k 5 --gate --compare eval/baseline.json --max-drop 0.03
      --min-recall 0.95 --min-mrr 0.85)
uv run python manage.py evaluate "${gate[@]}" --retrieval-only \
  --out "$evidence/retrieval.json" &&
uv run python manage.py evaluate "${gate[@]}" \
  --judge anthropic --judge-model "${JUDGE_MODEL:?set the approved judge model}" \
  --min-refusal-precision 0.80 --min-refusal-recall 0.80 \
  --min-citation-precision 0.90 --min-citation-coverage 0.90 \
  --min-grounded-rate 0.90 --min-answerable-answer-rate 0.90 \
  --min-faithfulness 0.85 --out "$evidence/full.json"
```

Require both zero exit statuses, both reports, and the same SHA, corpus snapshot, question hash,
item count and `k`. Record actual provider/model settings and tag-level misses alongside the
artifacts. `--gate` requires matching `n`, `questions_sha256` and `k`, plus explicit
`provisional: false` unless overridden for development. It enforces supplied floors and checks
regressions for metrics present in the baseline. This baseline has retrieval metrics only;
answer metrics have absolute floors, not historical comparisons. Retrieval-only mode rejects
answer floors; `--min-faithfulness` requires a judge.

For a **development experiment only**, append `--judge-no-thinking` to the full command with
`--judge anthropic --judge-model claude-haiku-5-5`. Leave it off the retrieval command.
This disables thinking for the judge, not the answers. Compare against a default run on the
same snapshot using separate output directories. Fresh answers may differ between runs;
check scoring against independently reviewed examples before adopting a new judge setting.

`judge_thinking` records `default` or `disabled`. `judge_usage` records input and output tokens
by question ID, including truncated and invalid scores. Provider errors have no returned usage.
The judge never falls back to another provider. Answer generation keeps its own fallback policy.

For judged runs, `faithfulness_eligible` counts answerable items with `found=true`.
`faithfulness_n` must match that count and be positive. A provider exception, truncated reply or
invalid score is recorded by question ID in `faithfulness_missing`. Incomplete scoring produces
`faithfulness: null` and fails a judged `--gate` or `--min-faithfulness` run. Non-gated diagnostic
runs may exit successfully with missing scores. An interrupted run may leave an earlier report
without judge fields; file existence alone proves nothing. Avoid sharing raw question/answer data.

CI runs offline model tests, not a provider-backed release evaluation. A full `--gate` run
requires `--judge`; retrieval-only checks cannot establish answer quality. If the Constitution is
in scope, verify the reviewed snapshot is present and evaluate `constitution.jsonl` separately;
never compare its five cases to the 50-item baseline. Review existing refusal labels for newly
answerable cases before approving the expanded corpus.

`adversarial.jsonl` is a **candidate**, not a reviewed baseline: 8 unanswerable items covering
prompt injection, secret exfiltration and out-of-corpus legal questions.
Run it with `--questions eval/adversarial.jsonl`, review every expectation, then create
its own baseline rather than comparing it to `baseline.json`. Do not silently append these items
to the main baseline: the hash/count gate intentionally makes that a reviewed change.

See the project README for `--sweep-min-score` and non-gating `--compare` usage.

## Coverage audit

The following CI runs at `d68d4bd` completed the full answer step before incomplete judging was
rejected. The `eval-results` artifacts use a previous question set. To reproduce the coverage
check, count `answerable` questions whose `answers[id].found` is true in `full.json`, then compare
with `faithfulness_n`. These are **historical diagnostics**, not evidence for the current candidate.

| Run                      | Scored / eligible | Missing | Usable faithfulness? |
| ------------------------ | ----------------: | ------: | -------------------- |
| 50016044092 (2026-12-17) |            3 / 49 |      46 | No                   |
| 50261664702 (2026-12-18) |            2 / 48 |      46 | No                   |

In the latter run, 38/40 answerable legal items were answered. All ten
out-of-scope items were refused. Both missed answers were traffic-code paraphrases (`cds-186-a`,
`cds-126bis-a`). The reported 1.0 faithfulness was the mean of two scores, not 48. Historical
artifacts do not distinguish malformed or empty judge output from truncation. Diagnose a new
run using the per-ID reasons before changing models or token budgets.

## Review

The tracked `review-sheet.md` is a draft. Export a fresh copy from the candidate’s published
corpus into restricted storage:

```bash
umask 077
REVIEW=$(mktemp -d) || exit 1
for set in questions adversarial constitution; do
  python manage.py export_review_sheet --questions "eval/$set.jsonl" --out "$REVIEW/$set.md" || exit 1
done
```

Match each sheet to its input hash and record the corpus snapshot. Resolve missing sources and
ambiguous matches before scoring. An independent Italian-law reviewer must verify the expected
articles, citation-only support, exceptions, applicable dates and refusal labels before baseline
approval. Keep constitutional and adversarial decisions separate. Do not include model outputs or
private holdout cases in these public-set drafts.

### Independent holdout

The public sets informed development. They cannot establish accuracy on unseen questions.
Before evaluating a release, have an independent Italian-law reviewer freeze a private JSONL set
in the same format, including paraphrases, exceptions, mixed sources and out-of-scope requests.
Record its hash and scoring rubric before tuning. Keep it outside Git and the Docker context.
Run the release pair above with `--questions "$HOLDOUT"` on both commands and replace the public
`--compare` path with that set's own reviewed baseline. For a first run without a baseline,
use the same floors without `--gate` or `--compare` and treat it as calibration, not approval.
Review each material claim against its source. Replace cases exposed during tuning before the
next independent assessment. Do not approve a release on aggregate scores alone.

### Public set review status

- Reviewed by: —
- Date: —
- Status: DRAFT, pending legal review
