from __future__ import annotations

import logging
from functools import partial
from typing import Any

from django.core.files import File
from django.core.files.storage import default_storage
from django.db import transaction

from accounts.audit import record_audit
from accounts.models import AuditEvent

from .models import Chunk, Document

logger = logging.getLogger(__name__)


def publish_ingestion(document_id: int, generation: int) -> None:
    """Send the task now; a broker failure is logged, never raised."""
    from .tasks import ingest_document

    try:
        ingest_document.delay(document_id, generation)
    except Exception:
        # The row is already committed as QUEUED; the reconciler re-enqueues it.
        logger.exception(
            "enqueue failed for document %s; the reconciler will retry",
            document_id,
            extra={"document_id": document_id},
        )


def resubmit(
    document: Document,
    *,
    new_file: tuple[str, File[Any]] | None = None,
    clear_file: bool = False,
    enqueue: bool = True,
    submitted_fingerprint: str = "",
) -> None:
    """Requeue a document under a new generation. The caller holds the row lock in atomic()."""
    document.status = Document.Status.QUEUED
    document.error = ""
    document.attempts = 0
    document.generation += 1
    document.lease_owner = None
    document.lease_expires_at = None
    document.submitted_fingerprint = submitted_fingerprint
    old_name = document.file.name if (new_file or clear_file) and document.file else None
    if new_file:
        name, content = new_file
        document.file.save(name, content, save=False)
    elif clear_file:
        document.file = ""
    document.save()
    if old_name and old_name != document.file.name:
        # On rollback the old file stays live; sweep_orphan_files cleans up the new one.
        transaction.on_commit(lambda: default_storage.delete(old_name))
    if enqueue:
        transaction.on_commit(partial(publish_ingestion, document.pk, document.generation))


def withdraw_document(document: Document, reason: str) -> None:
    """Unpublish a locked document while retaining its source and audit metadata.

    The caller normally resubmits the confirmed replacement first, which bumps the generation
    and fences any running worker. A withdrawn document can be resubmitted normally later.
    """
    Chunk.objects.filter(document_id=document.pk).delete()
    document.status = Document.Status.WITHDRAWN
    document.error = reason[:4000]
    document.chunk_count = 0
    document.ingested_fingerprint = ""
    document.ingested_at = None
    document.published_generation = None
    document.published_title = ""
    document.published_valid_as_of = None
    document.published_at = None
    document.lease_owner = None
    document.lease_expires_at = None
    document.save()
    # Same transaction as the unpublish: a withdrawal is never silent, nor audited if rolled back.
    record_audit(
        "document.withdraw",
        actor=AuditEvent.Actor.SYSTEM,
        target_type="document",
        target_id=document.pk,
        metadata={
            "collection": document.collection.slug if document.collection else "",
            "source_uri": document.source_uri,
            "generation": document.generation,
            "reason": reason[:500],
        },
    )


def delete_document(document: Document) -> None:
    """Delete the row (chunks cascade) now and its file once the transaction commits.

    A worker still ingesting it finds the row gone and ends SUPERSEDED/SKIPPED.
    """
    with transaction.atomic():
        # Serialise with a concurrent publish/resubmit holding the row lock.
        locked = Document.objects.select_for_update().filter(pk=document.pk).first()
        if locked is None:
            return
        name = locked.file.name
        locked.delete()
        if name:
            transaction.on_commit(lambda: default_storage.delete(name))
