"""Prometheus metrics and the /metrics endpoint"""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Callable, Iterator
from typing import Any

from django.conf import settings
from django.http import HttpRequest, HttpResponse, HttpResponseForbidden
from django.utils import timezone
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
    multiprocess,
)
from prometheus_client.core import GaugeMetricFamily

from config.health import _open

# One-off containers never pass through gunicorn's on_starting
if _prom_dir := os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
    os.makedirs(_prom_dir, exist_ok=True)

QUERY_SECONDS = Histogram(
    "rag_query_seconds",
    "Query pipeline latency by step",
    ["step"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 15, 30, 60, 120),
)
QUERY_TOTAL = Counter(
    "rag_query_total", "Answered queries", ["found", "grounded", "truncated", "aborted"]
)
QUERY_ERRORS = Counter("rag_query_errors_total", "Rejected or failed queries", ["code"])
GROUNDING_POLICY_TOTAL = Counter(
    "rag_grounding_policy_total", "Collection grounding-policy outcomes", ["policy", "outcome"]
)
TOKENS = Counter("rag_tokens_total", "LLM tokens", ["direction", "model"])
COST_USD = Counter("rag_cost_usd_total", "Estimated LLM spend in USD", ["model"])
TOP_SCORE = Histogram(
    "rag_top_score",
    "Best retrieval score per query",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
PROVIDER_ERRORS = Counter(
    "rag_provider_errors_total", "Provider call failures", ["provider", "kind"]
)
PROVIDER_FALLBACKS = Counter(
    "rag_provider_fallbacks_total", "Chat calls answered by the fallback model", ["from", "to"]
)
PROVIDER_CALLS = Counter("rag_provider_calls_total", "Provider calls", ["provider"])
PROVIDER_OVERLOADS = Counter(
    "rag_provider_overloads_total", "Provider calls rejected by admission limits", ["provider"]
)


def observe_query(result: Any, top_score: float | None) -> None:
    for step, ms in {**result.timings_ms, "total": result.latency_ms}.items():
        QUERY_SECONDS.labels(step).observe(ms / 1000)
    QUERY_TOTAL.labels(
        str(result.found), str(result.grounded), str(result.truncated), str(result.aborted)
    ).inc()
    policy = getattr(result, "grounding_policy", "warn")
    outcome = (
        "refused"
        if getattr(result, "policy_refused", False)
        else "ungrounded"
        if result.found and not result.grounded
        else "accepted"
    )
    GROUNDING_POLICY_TOTAL.labels(policy, outcome).inc()
    if top_score is not None:
        TOP_SCORE.observe(top_score)
    if result.calls:
        for call in result.calls:
            if not call.model:
                continue
            TOKENS.labels("in", call.model).inc(call.input_tokens)
            TOKENS.labels("out", call.model).inc(call.output_tokens)
            price_in, price_out = settings.LLM_PRICES_USD_PER_MTOK.get(call.model, (0.0, 0.0))
            COST_USD.labels(call.model).inc(
                (call.input_tokens * price_in + call.output_tokens * price_out) / 1e6
            )
    elif result.model:
        TOKENS.labels("in", result.model).inc(result.input_tokens)
        TOKENS.labels("out", result.model).inc(result.output_tokens)
        price_in, price_out = settings.LLM_PRICES_USD_PER_MTOK.get(result.model, (0.0, 0.0))
        COST_USD.labels(result.model).inc(
            (result.input_tokens * price_in + result.output_tokens * price_out) / 1e6
        )


def _normattiva_metrics() -> Iterator[GaugeMetricFamily]:
    from accounts.models import AuditEvent
    from documents.management.commands.seed_normattiva import CODES
    from documents.models import Document

    checks = AuditEvent.objects.filter(target_type="collection", target_id="codici")
    verified = checks.filter(action="corpus.refresh").first()
    attempt = checks.filter(action__in=("corpus.refresh", "corpus.refresh_failed")).first()
    expected = verified.metadata["expected"] if verified else {}
    yield GaugeMetricFamily(
        "rag_normattiva_last_check_timestamp_seconds",
        "Last successful complete live source check, not publication (0 if never)",
        value=verified.created_at.timestamp() if verified else 0,
    )
    yield GaugeMetricFamily(
        "rag_normattiva_last_attempt_success",
        "Latest complete refresh succeeded (1), failed (0), or never ran (-1)",
        value=int(attempt.action == "corpus.refresh") if attempt else -1,
    )
    current = GaugeMetricFamily(
        "rag_normattiva_current",
        "Published content matches the last complete check and has no update pending",
        labels=["code"],
    )
    published = GaugeMetricFamily(
        "rag_normattiva_published_timestamp_seconds",
        "Time of last publication for this act (0 if unavailable)",
        labels=["code"],
    )
    codes = set(CODES)
    docs = Document.objects.filter(collection__slug="codici", code__in=codes | {"cost"}).only(
        "code",
        "status",
        "published_at",
        "ingested_fingerprint",
        "generation",
        "published_generation",
    )
    by_code = {doc.code: doc for doc in docs}
    if settings.NORMATTIVA_CONSTITUTION_REVIEW or "cost" in by_code:
        codes.add("cost")
    for code in sorted(codes):
        doc = by_code.get(code)
        ready = (
            doc is not None
            and doc.status == Document.Status.READY
            and doc.published_generation == doc.generation
            and doc.published_at is not None
            and doc.ingested_fingerprint == expected.get(code)
        )
        current.add_metric([code], int(ready))
        published.add_metric(
            [code], doc.published_at.timestamp() if doc and doc.published_at else 0
        )
    yield current
    yield published


class DocumentsCollector:
    def describe(self) -> list[Any]:
        return []

    def collect(self) -> Iterator[GaugeMetricFamily]:
        from django.db.models import Count, Min

        from documents.models import BackupStatus, Document

        counts = dict(Document.objects.order_by().values_list("status").annotate(n=Count("id")))
        docs = GaugeMetricFamily("rag_documents", "Documents by status", labels=["status"])
        for status in Document.Status.values:
            docs.add_metric([status], counts.get(status, 0))
        yield docs
        oldest = Document.objects.filter(status=Document.Status.QUEUED).aggregate(
            m=Min("updated_at")
        )["m"]
        yield GaugeMetricFamily(
            "rag_oldest_queued_seconds",
            "Age of the longest-waiting queued document",
            value=(timezone.now() - oldest).total_seconds() if oldest else 0,
        )
        yield from _normattiva_metrics()
        backup = BackupStatus.objects.filter(pk=1).first()
        yield GaugeMetricFamily(
            "rag_backup_last_attempt_timestamp_seconds",
            "Completion time of the latest backup attempt (0 if never attempted)",
            value=backup.completed_at.timestamp() if backup else 0,
        )
        yield GaugeMetricFamily(
            "rag_backup_last_attempt_success",
            "Whether the latest backup attempt succeeded (-1 if never attempted)",
            value=-1 if backup is None else int(backup.status == "success"),
        )
        yield GaugeMetricFamily(
            "rag_backup_last_success_timestamp_seconds",
            "Completion time of the latest successful backup (0 if never successful)",
            value=backup.last_success_at.timestamp() if backup and backup.last_success_at else 0,
        )


REGISTRY.register(DocumentsCollector())


@_open
def metrics(request: HttpRequest) -> HttpResponse:
    try:
        addr = ipaddress.ip_address(request.META.get("REMOTE_ADDR", ""))
    except ValueError:
        return HttpResponseForbidden()
    if not any(
        addr in ipaddress.ip_network(c, strict=False) for c in settings.ALLOWED_METRICS_CIDRS
    ):
        return HttpResponseForbidden()
    registry = REGISTRY
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        registry = CollectorRegistry()
        collector: Callable[[CollectorRegistry], multiprocess.MultiProcessCollector] = (
            multiprocess.MultiProcessCollector
        )
        collector(registry)
        registry.register(DocumentsCollector())
    return HttpResponse(generate_latest(registry), content_type=CONTENT_TYPE_LATEST)
