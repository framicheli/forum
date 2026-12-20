"""Server-side breakdown of a load-test window from the query log.

k6 sees HTTP status, total latency and time to first byte. This adds what only the server knows:
per-step latency (condense, embed, retrieve with reranking, generate), outcome rates (refused,
ungrounded, policy-refused, aborted, truncated, retried), which model served each generation
(the fallback share), tokens and estimated cost per answer. Rejected requests (429/503, errors)
are not in the query log: take error rates from the k6 summary.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError, CommandParser
from django.utils import timezone

from accounts.models import ApiKey
from query.models import QueryLog

STEPS = ("condense", "embed", "retrieve", "generate")


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0..100), None for no data."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def _dist(values: list[float]) -> dict[str, float | None]:
    return {
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values) if values else None,
    }


def _cost(usage: list[dict[str, Any]]) -> float:
    total = 0.0
    for call in usage:
        price_in, price_out = settings.LLM_PRICES_USD_PER_MTOK.get(call.get("model", ""), (0, 0))
        total += (
            call.get("input_tokens", 0) * price_in + call.get("output_tokens", 0) * price_out
        ) / 1e6
    return total


def build_report(logs: list[QueryLog], since: datetime, until: datetime) -> dict[str, Any]:
    n = len(logs)
    seconds = max((until - since).total_seconds(), 1e-9)
    rate = (lambda pred: sum(1 for log in logs if pred(log)) / n) if n else (lambda pred: None)
    generate_models: Counter[str] = Counter()
    successful = sum(1 for log in logs if log.found and not log.aborted and not log.truncated)
    priced = all(
        call.get("model") in settings.LLM_PRICES_USD_PER_MTOK
        for log in logs
        for call in log.model_usage
    ) and not any(
        not log.model_usage and (log.found or log.input_tokens or log.output_tokens) for log in logs
    )
    for log in logs:
        for call in log.model_usage:
            if str(call.get("operation", "")).startswith("generate"):
                generate_models[call.get("model", "")] += 1
    tokens = [float(log.input_tokens + log.output_tokens) for log in logs]
    total_cost = sum(_cost(log.model_usage) for log in logs)
    return {
        "window": {"since": since.isoformat(), "until": until.isoformat(), "seconds": seconds},
        "queries": n,
        "successful_answers": successful,
        "throughput_qps": n / seconds,
        "latency_ms": {
            "total": _dist([log.latency_ms for log in logs]),
            **{
                step: _dist([float(log.timings_ms[step]) for log in logs if step in log.timings_ms])
                for step in STEPS
            },
        },
        "rates": {
            "answered": rate(lambda log: log.found and not log.aborted),
            "refused": rate(
                lambda log: not log.found and not log.policy_refused and not log.aborted
            ),
            "ungrounded": rate(lambda log: log.found and not log.grounded and not log.aborted),
            "policy_refused": rate(lambda log: log.policy_refused and not log.aborted),
            "retried": rate(lambda log: log.generation_attempts > 1),
            "aborted": rate(lambda log: log.aborted),
            "truncated": rate(lambda log: log.truncated),
        },
        "generate_calls_by_model": dict(generate_models.most_common()),
        "tokens_per_query": {
            "mean": sum(tokens) / n if n else None,
            **_dist(tokens),
        },
        "cost_usd": {
            "total": total_cost,
            "per_query_mean": total_cost / n if n else None,
            "per_answer_mean": total_cost / successful if priced and successful else None,
            "priced": priced,  # false: a model is missing from LLM_PRICES_USD_PER_MTOK
        },
    }


def _parse(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if timezone.is_aware(parsed) else parsed.replace(tzinfo=UTC)


def _fmt(value: float | None, unit: str = "") -> str:
    if value is None:
        return "-"
    return f"{value:.0f}{unit}" if unit == " ms" else f"{value:.3g}{unit}"


class Command(BaseCommand):
    help = "Summarize a load-test window (latency by step, outcomes, models, tokens, cost)."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("--since", required=True, help="ISO time the run started (UTC).")
        parser.add_argument("--until", help="ISO end time (default: now).")
        parser.add_argument(
            "--key-prefix",
            default="loadtest-",
            help="Only queries by keys whose name starts with this ('' = every query).",
        )
        parser.add_argument("--json", action="store_true", help="Print JSON instead of a table.")

    def handle(self, *args: Any, **options: Any) -> None:
        try:
            since = _parse(options["since"])
            until = _parse(options["until"]) if options["until"] else timezone.now()
        except ValueError as exc:
            raise CommandError(f"bad time: {exc}") from None
        if until <= since:
            raise CommandError("--until must be after --since")
        logs = QueryLog.objects.filter(created_at__gte=since, created_at__lt=until)
        if prefix := options["key_prefix"]:
            hashes = ApiKey.objects.filter(name__startswith=prefix).values_list(
                "key_hash", flat=True
            )
            logs = logs.filter(key_hash__in=list(hashes))
        report = build_report(
            list(logs.only(*_FIELDS).order_by("created_at")), since=since, until=until
        )
        if options["json"]:
            self.stdout.write(json.dumps(report, indent=2))
            return
        lines = [
            f"{report['queries']} queries in {report['window']['seconds']:.0f} s "
            f"({report['throughput_qps']:.2f} q/s)",
            "",
            "latency       p50      p95      p99      max",
        ]
        for name, dist in report["latency_ms"].items():
            lines.append(
                f"{name:<10}"
                + "".join(f"{_fmt(dist[k], ' ms'):>9}" for k in ("p50", "p95", "p99", "max"))
            )
        lines.append("")
        lines.append(
            "rates: "
            + ", ".join(
                f"{k} {_fmt(v * 100 if v is not None else None, '%')}"
                for k, v in report["rates"].items()
            )
        )
        lines.append(f"generate calls by model: {report['generate_calls_by_model'] or '-'}")
        tok = report["tokens_per_query"]
        lines.append(f"tokens/query: mean {_fmt(tok['mean'])}, p95 {_fmt(tok['p95'])}")
        cost = report["cost_usd"]
        per_answer = cost["per_answer_mean"]
        lines.append(
            f"cost: total ${cost['total']:.4f}, per query ${cost['per_query_mean'] or 0:.5f}"
            f", per successful answer ({report['successful_answers']}): "
            + (f"${per_answer:.5f}" if per_answer is not None else "n/a")
            + (
                ""
                if cost["priced"]
                else "  (UNPRICED: check model usage and LLM_PRICES_USD_PER_MTOK)"
            )
        )
        self.stdout.write("\n".join(lines))


_FIELDS = (
    "latency_ms",
    "timings_ms",
    "found",
    "grounded",
    "policy_refused",
    "generation_attempts",
    "aborted",
    "truncated",
    "model_usage",
    "input_tokens",
    "output_tokens",
    "created_at",
)
