from __future__ import annotations

import logging
import random
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import Token
from datetime import timedelta
from typing import Any

from celery import Task, shared_task
from celery.exceptions import SoftTimeLimitExceeded
from celery.signals import task_postrun, task_prerun
from django.conf import settings
from django.core.cache import cache
from django.core.management import call_command
from django.db import transaction
from django.db.models import Q
from django.utils import timezone

from config.logging import document_id_var, request_id_var
from providers import ProviderError, TransientProviderError

from . import ingestion
from .ingestion import Outcome
from .models import Document
from .parsing import ParseError
from .quotas import cleanup_reservations
from .services import publish_ingestion

logger = logging.getLogger(__name__)

MAX_RETRIES = 6


_tokens: dict[str, tuple[Token[str], Token[int | None]]] = {}


@task_prerun.connect
def _tag_logs_with_task(
    task_id: str,
    task: Any = None,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    **_: object,
) -> None:
    document_id = None
    if task is not None and task.name == ingest_document.name:
        document_id = (kwargs or {}).get("document_id", args[0] if args else None)
    _tokens[task_id] = (
        request_id_var.set(f"task_{task_id}"),
        document_id_var.set(document_id),
    )


@task_postrun.connect
def _restore_log_context(task_id: str, **_: object) -> None:
    if tokens := _tokens.pop(task_id, None):
        request_id_var.reset(tokens[0])
        document_id_var.reset(tokens[1])


def backoff_seconds(retries: int) -> int:
    """Exponential backoff with full jitter: ~10s, 20s, 40s ... capped at 10 minutes."""
    return random.randint(0, min(600, 10 * 2**retries))  # noqa: S311 - not crypto


@shared_task(bind=True, acks_late=True, max_retries=MAX_RETRIES)
def ingest_document(self: Task, document_id: int, generation: int | None = None) -> str:  # type: ignore[type-arg]
    # Legacy messages carry no generation: resolve it once, up front, so a failure below can
    # never be attributed to a newer submission.
    generation = (
        generation
        or Document.objects.filter(pk=document_id).values_list("generation", flat=True).first()
    )
    if generation is None:
        return Outcome.SKIPPED.value
    claimed: ingestion.Claim | None = None

    def remember_claim(value: ingestion.Claim) -> None:
        nonlocal claimed
        claimed = value

    try:
        result = ingestion.ingest_document(
            document_id,
            generation,
            background_heartbeat=True,
            on_claim=remember_claim,
        )
    except TransientProviderError as exc:
        if self.request.retries >= MAX_RETRIES:
            if claimed is not None:
                ingestion.mark_failed(
                    document_id,
                    generation,
                    f"Gave up after {MAX_RETRIES} retries: {exc}",
                    lease_owner=claimed.owner,
                )
            raise
        delay = backoff_seconds(self.request.retries)
        logger.warning("document %s transient failure, retry in %ss: %s", document_id, delay, exc)
        if claimed is not None:
            ingestion.requeue(
                document_id,
                generation,
                f"Retrying (attempt {self.request.retries + 1}): {exc}",
                lease_owner=claimed.owner,
            )
        raise self.retry(exc=exc, countdown=delay) from exc
    except (ParseError, ProviderError) as exc:
        logger.warning("document %s failed permanently: %s", document_id, exc)
        if claimed is not None:
            ingestion.mark_failed(document_id, generation, str(exc), lease_owner=claimed.owner)
        return "failed"
    except SoftTimeLimitExceeded:
        logger.error("document %s hit the soft time limit", document_id)
        if claimed is not None:
            ingestion.mark_failed(
                document_id,
                generation,
                "Exceeded the ingestion time limit",
                lease_owner=claimed.owner,
            )
        return "failed"
    except Exception as exc:
        logger.exception("document %s crashed", document_id)
        if claimed is not None:
            ingestion.mark_failed(
                document_id,
                generation,
                f"Internal error: {exc.__class__.__name__}",
                lease_owner=claimed.owner,
            )
        raise
    return result.outcome.value


@shared_task
def reconcile_ingestion() -> int:
    """Re-enqueue documents stranded by a lost message, a dead worker or a broker outage.

    A QUEUED row whose message is merely slow may be enqueued twice; claim/generation fencing
    makes the duplicate a no-op.
    """
    cleanup_reservations()
    now = timezone.now()
    queued_before = now - timedelta(seconds=settings.INGEST_REQUEUE_AFTER_SECONDS)
    lease_before = now - timedelta(seconds=settings.INGEST_STALE_LEASE_SECONDS)
    with transaction.atomic():
        stranded = list(
            Document.objects.select_for_update(skip_locked=True)
            .filter(
                Q(status=Document.Status.QUEUED, updated_at__lt=queued_before)
                | Q(status=Document.Status.PROCESSING, updated_at__lt=lease_before)
            )
            .values_list("pk", "generation")
        )
        Document.objects.filter(pk__in=[pk for pk, _ in stranded]).update(
            status=Document.Status.QUEUED,
            lease_owner=None,
            lease_expires_at=None,
            updated_at=now,
        )
    for pk, generation in stranded:  # after commit, so workers see the QUEUED rows
        publish_ingestion(pk, generation)
    return len(stranded)


@contextmanager
def _single_run(name: str, ttl: int) -> Iterator[bool]:
    """Cache lock: yields False when another run holds it. The TTL frees it after a crash."""
    key = f"lock:{name}"
    got = cache.add(key, 1, ttl)
    try:
        yield got
    finally:
        if got:
            cache.delete(key)


@shared_task(soft_time_limit=1500, time_limit=1800)
def refresh_normattiva() -> None:
    """Re-download the Codici ZIP and enqueue changed codes (unchanged ones are skipped)."""
    with _single_run("refresh-normattiva", 3600) as got:
        if not got:
            logger.warning("refresh-normattiva already running; skipped")
            return
        call_command("seed_normattiva", refresh=True)  # no --sync: ingestion is enqueued


@shared_task(soft_time_limit=1500, time_limit=1800)
def sweep_orphan_files() -> None:
    call_command("sweep_orphan_files")


@shared_task(soft_time_limit=3000, time_limit=3300)
def maintain_index() -> None:
    with _single_run("maintain-index", 3600) as got:
        if not got:
            logger.warning("maintain-index already running; skipped")
            return
        call_command("maintain_index")
