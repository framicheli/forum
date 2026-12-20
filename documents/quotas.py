"""Atomic daily ingestion-work quotas for API submissions.

Submissions consume documents and bytes even if ingestion later fails: fetching/parsing failed
content is real work. URL byte reservations settle down to the downloaded size. Chunk work is
charged once, before embedding, and is intentionally retained after later failures.
"""

from __future__ import annotations

from datetime import UTC, date, timedelta

from django.conf import settings
from django.db import transaction
from django.db.models import F
from django.utils import timezone

from .models import (
    Collection,
    CollectionIngestionUsage,
    Document,
    IngestionReservation,
    KeyIngestionUsage,
)


class IngestionQuotaExceeded(Exception):
    """A per-key or per-collection daily ingestion-work quota would be exceeded."""


def _today() -> date:
    return timezone.now().astimezone(UTC).date()


def _over(limit: int, current: int, additional: int) -> bool:
    return limit > 0 and current + additional > limit


def _check_key(key_hash: str, day: date, documents: int, bytes_: int, chunks: int) -> None:
    usage, _ = KeyIngestionUsage.objects.select_for_update().get_or_create(
        key_hash=key_hash, day=day
    )
    if (
        _over(settings.INGEST_DAILY_DOCUMENTS_PER_KEY, usage.documents, documents)
        or _over(settings.INGEST_DAILY_BYTES_PER_KEY, usage.bytes, bytes_)
        or _over(settings.INGEST_DAILY_CHUNKS_PER_KEY, usage.chunks, chunks)
    ):
        raise IngestionQuotaExceeded("daily API-key ingestion quota exceeded")
    KeyIngestionUsage.objects.filter(pk=usage.pk).update(
        documents=F("documents") + documents,
        bytes=F("bytes") + bytes_,
        chunks=F("chunks") + chunks,
    )


def _check_collection(
    collection: Collection, day: date, documents: int, bytes_: int, chunks: int
) -> None:
    usage, _ = CollectionIngestionUsage.objects.select_for_update().get_or_create(
        collection=collection, day=day
    )
    if (
        _over(settings.INGEST_DAILY_DOCUMENTS_PER_COLLECTION, usage.documents, documents)
        or _over(settings.INGEST_DAILY_BYTES_PER_COLLECTION, usage.bytes, bytes_)
        or _over(settings.INGEST_DAILY_CHUNKS_PER_COLLECTION, usage.chunks, chunks)
    ):
        raise IngestionQuotaExceeded("daily collection ingestion quota exceeded")
    CollectionIngestionUsage.objects.filter(pk=usage.pk).update(
        documents=F("documents") + documents,
        bytes=F("bytes") + bytes_,
        chunks=F("chunks") + chunks,
    )


@transaction.atomic
def reserve_submission(
    document: Document, *, key_hash: str, bytes_reserved: int, is_url: bool
) -> None:
    """Charge one generation. Must run in the same outer transaction as resubmit()."""
    if document.collection is None:
        raise ValueError("API ingestion reservations require a collection")
    day = _today()
    _check_key(key_hash, day, 1, bytes_reserved, 0)
    _check_collection(document.collection, day, 1, bytes_reserved, 0)
    IngestionReservation.objects.create(
        document=document,
        generation=document.generation + 1,  # resubmit() performs this increment next
        key_hash=key_hash,
        collection=document.collection,
        day=day,
        bytes_reserved=bytes_reserved,
        bytes_actual=None if is_url else bytes_reserved,
        settled_at=None if is_url else timezone.now(),
    )


@transaction.atomic
def settle_url_bytes(document_id: int, generation: int, actual_bytes: int) -> None:
    """Release the unused part of a URL's maximum-size reservation, exactly once."""
    reservation = (
        IngestionReservation.objects.select_for_update()
        .filter(document_id=document_id, generation=generation, settled_at__isnull=True)
        .first()
    )
    if reservation is None:
        return
    if actual_bytes > reservation.bytes_reserved:
        raise ValueError("actual URL bytes exceed the reservation")
    # Keep the same key -> collection lock order as initial reservation and chunk charging.
    key_usage, _ = KeyIngestionUsage.objects.select_for_update().get_or_create(
        key_hash=reservation.key_hash, day=reservation.day
    )
    collection_usage, _ = CollectionIngestionUsage.objects.select_for_update().get_or_create(
        collection=reservation.collection, day=reservation.day
    )
    released = reservation.bytes_reserved - actual_bytes
    KeyIngestionUsage.objects.filter(pk=key_usage.pk).update(bytes=F("bytes") - released)
    CollectionIngestionUsage.objects.filter(pk=collection_usage.pk).update(
        bytes=F("bytes") - released
    )
    reservation.bytes_actual = actual_bytes
    reservation.settled_at = timezone.now()
    reservation.save(update_fields=["bytes_actual", "settled_at"])


@transaction.atomic
def cleanup_reservations() -> int:
    """Bound audit-row growth without deleting reservations for pending generations."""
    cutoff = timezone.now() - timedelta(days=settings.INGEST_RESERVATION_RETENTION_DAYS)
    ids = list(
        IngestionReservation.objects.filter(
            created_at__lt=cutoff,
            settled_at__isnull=False,
            document__status__in=[
                Document.Status.READY,
                Document.Status.FAILED,
                Document.Status.WITHDRAWN,
            ],
        ).values_list("pk", flat=True)[:1000]
    )
    if ids:
        IngestionReservation.objects.filter(pk__in=ids).delete()
    return len(ids)


@transaction.atomic
def charge_chunks(document_id: int, generation: int, chunks: int) -> None:
    """Charge parsed chunks once per generation, before any paid embedding call."""
    reservation = (
        IngestionReservation.objects.select_for_update()
        .filter(document_id=document_id, generation=generation)
        .first()
    )
    if reservation is None or reservation.chunks_charged:  # management seeds have no reservation
        return
    _check_key(reservation.key_hash, reservation.day, 0, 0, chunks)
    _check_collection(reservation.collection, reservation.day, 0, 0, chunks)
    reservation.chunks_charged = True
    reservation.save(update_fields=["chunks_charged"])
