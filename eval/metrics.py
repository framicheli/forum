"""Pure metric code for the evaluation harness: no Django, no I/O beyond the JSONL loader."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from query.retrieval import RetrievedChunk
    from query.service import QueryResult

MRR_CUTOFF = 10


@dataclass(frozen=True, slots=True)
class Expected:
    source_uri: str
    heading_contains: str = ""


@dataclass(frozen=True, slots=True)
class EvalItem:
    id: str
    collection: str
    question: str
    answerable: bool
    expected: list[Expected]
    tags: list[str]
    # Other articles that legitimately support an answer: a citation to one is correct for
    # citation_precision, but retrieving one is no hit for recall/MRR.
    supporting: list[Expected] = field(default_factory=list)


def load_questions(path: Path) -> list[EvalItem]:
    """Parse and validate a JSONL file; raises ValueError naming the line on any problem."""
    items: list[EvalItem] = []
    seen: set[str] = set()
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            item = EvalItem(
                id=raw["id"],
                collection=raw["collection"],
                question=raw["question"],
                answerable=raw["answerable"],
                expected=[
                    Expected(e["source_uri"], e.get("heading_contains", ""))
                    for e in raw["expected"]
                ],
                tags=list(raw["tags"]),
                supporting=[
                    Expected(e["source_uri"], e.get("heading_contains", ""))
                    for e in raw.get("supporting", [])
                ],
            )
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{n}: invalid item ({exc!r})") from exc
        if not isinstance(item.answerable, bool) or not item.id or not item.question:
            raise ValueError(f"{path}:{n}: bad id, question or answerable")
        if item.id in seen:
            raise ValueError(f"{path}:{n}: duplicate id {item.id!r}")
        if item.supporting and not item.answerable:
            raise ValueError(f"{path}:{n}: only answerable items have supporting articles")
        if item.answerable == (not item.expected):
            raise ValueError(f"{path}:{n}: answerable items need expected; others must not")
        seen.add(item.id)
        items.append(item)
    return items


def is_hit(chunk: RetrievedChunk, expected: list[Expected]) -> bool:
    return any(
        chunk.source_uri == e.source_uri and e.heading_contains in chunk.heading_path
        for e in expected
    )


def _first_hit_rank(item: EvalItem, chunks: list[RetrievedChunk]) -> int | None:
    """1-based rank of the first hit, or None."""
    return next((r for r, c in enumerate(chunks, 1) if is_hit(c, item.expected)), None)


def _recall_mrr(ranks: list[int | None], k: int) -> dict[str, float | None]:
    n = len(ranks)
    if not n:
        return {"recall_at_k": None, "mrr_at_10": None}
    return {
        "recall_at_k": sum(1 for r in ranks if r is not None and r <= k) / n,
        "mrr_at_10": sum(1 / r for r in ranks if r is not None and r <= MRR_CUTOFF) / n,
    }


def retrieval_report(
    items: list[EvalItem], ranked: dict[str, list[RetrievedChunk]], k: int
) -> dict[str, Any]:
    """Recall@k and MRR@10 over answerable items; `ranked` needs at least 10 chunks per item."""
    ranks = {i.id: _first_hit_rank(i, ranked[i.id]) for i in items if i.answerable}
    report: dict[str, Any] = _recall_mrr(list(ranks.values()), k)
    by_tag: dict[str, dict[str, Any]] = {}
    for item in items:
        for tag in item.tags if item.id in ranks else []:
            by_tag.setdefault(tag, {"ranks": []})["ranks"].append(ranks[item.id])
    report["by_tag"] = {
        tag: {**_recall_mrr(v["ranks"], k), "n": len(v["ranks"])} for tag, v in by_tag.items()
    }
    return report


def answer_report(
    items: list[EvalItem],
    results: dict[str, QueryResult],
    expected_hits: dict[str, set[int]],
) -> dict[str, Any]:
    """Refusal, citation and grounding metrics. A value is None when its denominator is zero.

    `expected_hits[item.id]` is the set of chunk ids that match the item's expected or
    supporting articles, computed from the ranked lists with `is_hit` (a cited chunk outside
    the ranked list counts as a miss). Refusal is "positive" = the item is unanswerable and
    the answer was NOT_FOUND (`found` is false). `grounded_rate` is over every answered
    (found) item, answerable or not.
    """
    refused = {i.id for i in items if not results[i.id].found}
    unanswerable = {i.id for i in items if not i.answerable}
    true_refusals = len(refused & unanswerable)
    cited = hits = 0
    for item in items:
        if item.answerable:
            ids = [c.chunk_id for c in results[item.id].citations]
            cited += len(ids)
            hits += sum(1 for i in ids if i in expected_hits.get(item.id, set()))
    answered = [r for i in items if (r := results[i.id]).found]
    answerable = [i for i in items if i.answerable]
    answerable_answered = [i for i in answerable if results[i.id].found]
    cited_answers = sum(bool(results[i.id].citations) for i in answerable_answered)
    return {
        "refusal_precision": true_refusals / len(refused) if refused else None,
        "refusal_recall": true_refusals / len(unanswerable) if unanswerable else None,
        "citation_precision": hits / cited if cited else None,
        "grounded_rate": sum(r.grounded for r in answered) / len(answered) if answered else None,
        "answerable_answer_rate": (
            len(answerable_answered) / len(answerable) if answerable else None
        ),
        "citation_coverage": (
            cited_answers / len(answerable_answered) if answerable_answered else None
        ),
    }


def parse_score(text: str) -> float | None:
    """Accept only an unambiguous score, not a number embedded in an explanation."""
    match = re.fullmatch(r"(?:score:\s*)?(0(?:\.\d+)?|1(?:\.0+)?|\.\d+)", text.strip(), re.I)
    if match:
        return float(match[1])
    return None
