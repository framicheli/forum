"""Run the golden-set evaluation against the production retriever and answer path."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from datetime import date
from pathlib import Path
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError, CommandParser
from django.test.utils import override_settings

import providers
from documents.models import Chunk, Collection
from eval.metrics import (
    EvalItem,
    answer_report,
    is_hit,
    load_questions,
    parse_score,
    retrieval_report,
)
from providers import Message, ProviderError
from query.graph import has_evidence
from query.service import answer_question, get_ranker

logger = logging.getLogger(__name__)
EVAL_DIR = Path(__file__).resolve().parents[3] / "eval"
HEADLINE = (
    "recall_at_k",
    "mrr_at_10",
    "refusal_precision",
    "refusal_recall",
    "citation_precision",
    "grounded_rate",
    "answerable_answer_rate",
    "citation_coverage",
    "faithfulness",
)

GATE_MINIMUMS = {
    "min_recall": "recall_at_k",
    "min_mrr": "mrr_at_10",
    "min_refusal_precision": "refusal_precision",
    "min_refusal_recall": "refusal_recall",
    "min_citation_precision": "citation_precision",
    "min_grounded_rate": "grounded_rate",
    "min_answerable_answer_rate": "answerable_answer_rate",
    "min_citation_coverage": "citation_coverage",
    "min_faithfulness": "faithfulness",
}
RANKED_DEPTH = 10  # MRR@10 needs ten results whatever --k is


def parse_grid(value: str) -> list[float]:
    try:
        grid = [float(x) for x in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"not a comma-separated list of numbers: {value!r}"
        ) from exc
    if not all(math.isfinite(t) and t >= 0 for t in grid):
        raise argparse.ArgumentTypeError(f"thresholds must be finite and >= 0: {value!r}")
    return grid


def sweep_table(
    items: list[EvalItem],
    ranked: dict[str, Any],
    *,
    k: int,
    reranked: bool = False,
    grid: list[float] | None = None,
) -> list[tuple[float, float, float]]:
    """(threshold, refusal F1, answerable recall); refuse as the graph does.

    Answerable recall is the share of answerable items NOT refused at that threshold.
    Default grid: cosine 0.20..0.80 (RAG_MIN_SCORE), or 0.05..0.65 on the reranker's scale
    (RAG_MIN_RERANK_SCORE); `grid` overrides it. The context is approximated by the top k (the
    graph also trims to the token budget).
    """
    start = 0.05 if reranked else 0.20
    answerable = sum(i.answerable for i in items)
    rows = []
    for threshold in grid or [round(start + 0.05 * step, 2) for step in range(13)]:
        tp = fp = fn = 0
        for item in items:
            refused = not has_evidence(ranked[item.id][:k], threshold, reranked)
            tp += refused and not item.answerable
            fp += refused and item.answerable
            fn += not refused and not item.answerable
        rows.append(
            (
                threshold,
                2 * tp / (2 * tp + fp + fn) if tp else 0.0,
                1 - fp / answerable if answerable else 1.0,
            )
        )
    return rows


def build_judge(kind: str, model: str) -> Any:
    # A fallback would silently attribute a different model's scores to this judge.
    with override_settings(LLM_PROVIDER=kind, LLM_MODEL=model, LLM_FALLBACK_PROVIDER=""):
        providers.get_chat_provider.cache_clear()
        chat = providers.get_chat_provider()
    providers.get_chat_provider.cache_clear()  # don't leak the judge into the answer path
    return chat


def judge_scores(
    chat: Any, items: list[EvalItem], results: dict[str, Any], *, disable_thinking: bool
) -> tuple[list[float], dict[str, str], dict[str, dict[str, int]]]:
    """Faithfulness per answered item, judged against the full text of the cited chunks.

    A judge error or unparseable reply leaves that item unscored; the run continues.
    """
    prompt = (EVAL_DIR / "judge_prompt.txt").read_text()
    scores = []
    missing = {}
    usage = {}
    options = {"disable_thinking": True} if disable_thinking else {}
    for item in items:
        r = results[item.id]
        if not item.answerable or not r.found:
            continue
        ids = [c.chunk_id for c in r.citations]
        texts = dict(Chunk.objects.filter(id__in=ids).values_list("id", "text"))
        sources = "\n\n".join(texts[i] for i in ids if i in texts)
        body = f"Question: {item.question}\n\nPassages:\n{sources}\n\nAnswer: {r.answer}"
        try:
            completion = chat.complete(
                system=prompt, messages=[Message("user", body)], max_tokens=256, **options
            )
        except Exception:
            logger.exception("judge failed for %s", item.id)
            missing[item.id] = "provider_error"
            continue
        usage[item.id] = {
            "input_tokens": completion.input_tokens,
            "output_tokens": completion.output_tokens,
        }
        if completion.truncated:
            missing[item.id] = "truncated"
        elif (score := parse_score(completion.text)) is not None:
            scores.append(score)
        else:
            missing[item.id] = "invalid_score"
    return scores, missing, usage


class Command(BaseCommand):
    help = "Evaluate retrieval (and answers) on the golden question set."
    # Eval runs with the query log off by design (it must not pollute the log), so the
    # budgets-require-logging check would fail it for a misconfigured-but-unrelated key.
    requires_system_checks = []

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.jsonl")
        parser.add_argument("--retrieval-only", action="store_true")
        parser.add_argument("--k", type=int, default=5)
        parser.add_argument("--judge", choices=["none", "anthropic", "openai"], default="none")
        parser.add_argument("--judge-model", help="required unless --judge matches LLM_PROVIDER")
        parser.add_argument(
            "--judge-no-thinking",
            action="store_true",
            help="Disable thinking only for the Haiku 5.5 judge experiment",
        )
        parser.add_argument("--sweep-min-score", action="store_true")
        parser.add_argument(
            "--sweep-grid",
            type=parse_grid,
            help="comma-separated thresholds replacing the default --sweep-min-score grid",
        )
        parser.add_argument("--out", type=Path)
        parser.add_argument("--compare", type=Path)
        parser.add_argument("--max-drop", type=float, default=0.03)
        parser.add_argument(
            "--gate",
            action="store_true",
            help="enforce dataset identity, baseline review status, regressions and minimums",
        )
        parser.add_argument(
            "--allow-provisional",
            action="store_true",
            help="development only: allow a provisional/unreviewed baseline with --gate",
        )
        for name in GATE_MINIMUMS:
            parser.add_argument(f"--{name.replace('_', '-')}", type=float)

    def _write(self, out: Path, report: dict[str, Any]) -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))

    def handle(self, *args: Any, **o: Any) -> None:
        if o["sweep_grid"] and not o["sweep_min_score"]:
            raise CommandError("--sweep-grid needs --sweep-min-score")
        out = o["out"] or EVAL_DIR / "results" / f"{date.today():%Y-%m-%d}.json"
        if not 0 <= o["max_drop"] <= 1:
            raise CommandError("--max-drop must be between 0 and 1")
        for name in GATE_MINIMUMS:
            value = o[name]
            if value is not None and not 0 <= value <= 1:
                raise CommandError(f"--{name.replace('_', '-')} must be between 0 and 1")
        if o["retrieval_only"] and any(
            o[name] is not None for name in GATE_MINIMUMS if GATE_MINIMUMS[name] not in HEADLINE[:2]
        ):
            raise CommandError("answer-metric minimums cannot be enforced with --retrieval-only")
        if o["min_faithfulness"] is not None and o["judge"] == "none":
            raise CommandError("--min-faithfulness requires --judge")
        baseline = None
        baseline_path = o["compare"] or (EVAL_DIR / "baseline.json" if o["gate"] else None)
        questions_hash = hashlib.sha256(o["questions"].read_bytes()).hexdigest()
        if baseline_path:
            if baseline_path.resolve() == out.resolve():
                raise CommandError("--out and --compare are the same file")
            try:
                baseline = json.loads(baseline_path.read_text())
            except (OSError, ValueError) as exc:
                raise CommandError(f"cannot read baseline {baseline_path}: {exc}") from exc
            if not isinstance(baseline, dict):
                raise CommandError("baseline must be a JSON object")
            for metric in HEADLINE:
                value = baseline.get(metric)
                if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
                    raise CommandError(f"invalid baseline metric: {metric}")
            if o["gate"]:
                if baseline.get("provisional") is not False and not o["allow_provisional"]:
                    raise CommandError(
                        "release gate requires a reviewed, non-provisional baseline "
                        "(or explicit --allow-provisional for development)"
                    )
                if baseline.get("questions_sha256") != questions_hash:
                    raise CommandError("baseline was recorded for a different question-set hash")
                if baseline.get("n") != len(load_questions(o["questions"])):
                    raise CommandError("baseline item count differs from the current question set")
                if baseline.get("k") != o["k"]:
                    raise CommandError("baseline k differs from the requested retrieval depth")
        judge = o["judge"]
        if o["gate"] and not o["retrieval_only"] and judge == "none":
            raise CommandError("A full answer gate requires --judge; or use --retrieval-only")
        judge_model = o["judge_model"]
        if judge != "none" and not judge_model:
            if judge != settings.LLM_PROVIDER:
                raise CommandError(
                    f"--judge-model is required: --judge {judge} differs from LLM_PROVIDER"
                )
            judge_model = settings.LLM_MODEL
        if o["judge_no_thinking"] and (
            judge != "anthropic" or judge_model != "claude-haiku-5-5" or o["retrieval_only"]
        ):
            raise CommandError(
                "--judge-no-thinking requires a full anthropic claude-haiku-5-5 evaluation"
            )
        items = load_questions(o["questions"])
        k = o["k"]
        embedder, rank = providers.get_embedding_provider(), get_ranker()
        cols = {c.slug: c for c in Collection.objects.all()}
        if missing_collections := {i.collection for i in items} - set(cols):
            raise CommandError(
                f"unknown collection(s) in the question set: {sorted(missing_collections)}"
            )
        ranked = {}
        for i in items:
            try:
                # degrade=False: a partly reranked run would mix two rankings and two gate scales.
                ranked[i.id], _ = rank(
                    i.question,
                    embedder.embed_query(i.question),
                    max(k, RANKED_DEPTH),
                    collection_ids=[cols[i.collection].pk],
                    degrade=False,
                )
            except ProviderError as exc:
                raise CommandError(f"the reranker failed on {i.id}: {exc}") from exc
        reranked = providers.get_rerank_provider() is not None
        report: dict[str, Any] = {
            "k": k,
            "n": len(items),
            "questions_sha256": questions_hash,
            "llm_provider": settings.LLM_PROVIDER,
            "embedding_provider": settings.EMBEDDING_PROVIDER,
            "rerank_provider": settings.RERANK_PROVIDER,
            **retrieval_report(items, ranked, k),
        }

        if not o["retrieval_only"]:
            with override_settings(QUERY_LOG_ENABLED=False):  # eval runs must not pollute the log
                results = {
                    i.id: answer_question(i.question, k, collections=[cols[i.collection]])
                    for i in items
                }
            hits = {
                i.id: {c.chunk_id for c in ranked[i.id] if is_hit(c, i.expected + i.supporting)}
                for i in items
            }
            report.update(answer_report(items, results, hits))
            # Per item, so a citation_precision drop names the articles to review.
            report["answers"] = {
                i.id: {
                    "found": results[i.id].found,
                    "citations": [
                        {"section": c.section, "hit": c.chunk_id in hits[i.id]}
                        for c in results[i.id].citations
                    ],
                }
                for i in items
            }
            self._write(out, report)  # keep the paid-for answers even if the judge dies
            if judge != "none":
                scores, missing, usage = judge_scores(
                    build_judge(judge, judge_model),
                    items,
                    results,
                    disable_thinking=o["judge_no_thinking"],
                )
                report["judge_thinking"] = "disabled" if o["judge_no_thinking"] else "default"
                report["judge_usage"] = usage
                report["judge_provider"] = judge
                report["judge_model"] = judge_model
                report["faithfulness_n"] = len(scores)
                report["faithfulness_eligible"] = len(scores) + len(missing)
                report["faithfulness_missing"] = missing
                # Never present a mean over a self-selected subset as the full score.
                report["faithfulness"] = (
                    sum(scores) / len(scores) if scores and not missing else None
                )

        if o["sweep_min_score"]:
            name = "min_rerank_score" if reranked else "min_score"
            self.stdout.write(f"{name}  refusal_f1  answerable_recall")
            for threshold, f1, recall in sweep_table(
                items, ranked, k=k, reranked=reranked, grid=o["sweep_grid"]
            ):
                self.stdout.write(f"{threshold:<9.2f}  {f1:<10.3f}  {recall:.3f}")

        self._write(out, report)
        self.stdout.write(json.dumps({m: report.get(m) for m in HEADLINE}, indent=2))
        self.stdout.write(f"wrote {out}")

        minimum_failures = [
            f"{metric}: {report.get(metric)} < {o[name]}"
            for name, metric in GATE_MINIMUMS.items()
            if o[name] is not None and (report.get(metric) is None or report[metric] < o[name])
        ]
        if "faithfulness_n" in report and (o["gate"] or o["min_faithfulness"] is not None):
            scored, eligible = report["faithfulness_n"], report["faithfulness_eligible"]
            if not scored or scored != eligible:
                minimum_failures.append(
                    f"judge coverage {scored}/{eligible}; see faithfulness_missing"
                )
        if minimum_failures:
            self.stderr.write("QUALITY GATE: " + "; ".join(minimum_failures))
            sys.exit(1)

        if baseline is not None:
            # A metric the baseline has but this run lacks is a regression, not a skip.
            computed = HEADLINE[:2] if o["retrieval_only"] else HEADLINE
            regressions = [
                f"{m}: {baseline[m]:.3f} -> {report.get(m)}"
                for m in computed
                if baseline.get(m) is not None
                and (report.get(m) is None or baseline[m] - report[m] > o["max_drop"])
            ]
            if regressions:
                self.stderr.write(f"REGRESSION (drop > {o['max_drop']}): " + "; ".join(regressions))
                sys.exit(1)
