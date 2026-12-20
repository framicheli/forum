"""Ingestion: claim -> load -> fingerprint -> parse -> chunk -> embed -> swap chunks."""

from __future__ import annotations

import hashlib
import logging
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from pathlib import PurePosixPath
from urllib.parse import urlparse

from django.conf import settings
from django.core.files.base import ContentFile
from django.db import close_old_connections, connection, transaction
from django.db.models import F, Q
from django.utils import timezone
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from providers import EmbeddingProvider, TransientProviderError, get_embedding_provider

from .chunking import CHUNKER_VERSION, ChunkSpec, TokenCounter, chunk_sections
from .fetching import fetch_url
from .models import LANGUAGES, Chunk, Document
from .parsing import ParseError
from .quotas import charge_chunks, settle_url_bytes
from .sandbox import parse_document

logger = logging.getLogger(__name__)

_EXTENSIONS = {
    ".md": Document.Format.MARKDOWN,
    ".markdown": Document.Format.MARKDOWN,
    ".html": Document.Format.HTML,
    ".htm": Document.Format.HTML,
    ".rst": Document.Format.RST,
    ".pdf": Document.Format.PDF,
    ".txt": Document.Format.TEXT,
}
_CONTENT_TYPES = {
    "text/markdown": Document.Format.MARKDOWN,
    "text/html": Document.Format.HTML,
    "application/pdf": Document.Format.PDF,
    "text/plain": Document.Format.TEXT,
    "text/x-rst": Document.Format.RST,
}


def detect_format(name: str, content_type: str = "") -> str | None:
    path = urlparse(name).path if "://" in name else name  # drop ?query/#fragment from URLs only
    fmt = _EXTENSIONS.get(PurePosixPath(path).suffix.lower())
    if fmt is None and content_type:
        fmt = _CONTENT_TYPES.get(content_type.split(";")[0].strip().lower())
    return fmt


def chunk_spec(fmt: str = "") -> ChunkSpec:
    return ChunkSpec(
        target_tokens=settings.CHUNK_TARGET_TOKENS,
        max_tokens=settings.CHUNK_MAX_TOKENS,
        overlap_tokens=settings.CHUNK_OVERLAP_TOKENS,
        # An article is the unit of citation: never merge short articles into one chunk.
        min_tokens=0
        if fmt in (Document.Format.AKN, Document.Format.CONSTITUTION)
        else settings.CHUNK_MIN_TOKENS,
    )


def fingerprint(
    content: bytes,
    embedder: EmbeddingProvider,
    spec: ChunkSpec,
    *,
    title: str,
    source_url: str,
    valid_as_of: date | None = None,
) -> str:
    """Identity of an ingestion result: same bytes, model, chunking, title and source URL
    (chunk citation links embed the URL) = same chunks."""
    h = hashlib.sha256(content)
    h.update(
        f"|{title}|{source_url}|{valid_as_of}|{embedder.name}:{embedder.model}:{embedder.dim}|chunker:{CHUNKER_VERSION}:"
        f"{spec.target_tokens}:{spec.max_tokens}:{spec.overlap_tokens}:{spec.min_tokens}".encode()
    )
    return h.hexdigest()


def with_header(document_title: str, heading_path: str, text: str) -> str:
    """Use the same heading context for embedding, vector reuse and reranking."""
    header = heading_path or document_title
    if document_title and not header.startswith(document_title):
        header = f"{document_title} > {header}"
    return f"{header}\n\n{text}"


SEARCH_VECTOR_SQL = """
    UPDATE documents_chunk
    SET search_vector = setweight(to_tsvector(%s::regconfig, heading_path), 'A')
                        || setweight(to_tsvector(%s::regconfig, text), 'B')
    WHERE document_id = %s
"""


def update_search_vectors(document_id: int, language: str, *, only_missing: bool = False) -> None:
    """(Re)compute the full-text vectors of a document's chunks; the config is a bound parameter."""
    if language not in LANGUAGES:
        raise ValueError(f"unsupported language {language!r}")
    sql = SEARCH_VECTOR_SQL + (" AND search_vector IS NULL" if only_missing else "")
    with connection.cursor() as cursor:
        cursor.execute(sql, [language, language, document_id])


class Outcome(StrEnum):
    INGESTED = "ingested"
    UNCHANGED = "unchanged"
    SKIPPED = "skipped"  # another worker owns it, or it was deleted
    SUPERSEDED = "superseded"  # resubmitted while this worker was running


class Superseded(Exception):
    """The document moved to a newer generation; this worker must stop writing."""


@dataclass(frozen=True, slots=True)
class Claim:
    generation: int
    owner: uuid.UUID


@dataclass(frozen=True, slots=True)
class Result:
    outcome: Outcome
    chunk_count: int = 0


def claim(document_id: int, generation: int | None = None) -> Claim | None:
    """Atomically claim a document and return its generation and unique lease owner.

    `generation=None` means the current one (legacy tasks queued without a generation).
    Expired leases are reclaimable, but the old owner loses every subsequent write fence.
    """
    rows = Document.objects.filter(pk=document_id)
    if generation is None:
        generation = rows.values_list("generation", flat=True).first()
        if generation is None:
            return None
    now = timezone.now()
    stale_before = now - timedelta(seconds=settings.INGEST_STALE_LEASE_SECONDS)
    owner = uuid.uuid4()
    claimed = (
        rows.filter(generation=generation)
        .filter(
            Q(status=Document.Status.QUEUED)
            | Q(status=Document.Status.PROCESSING, lease_expires_at__lt=now)
            | Q(
                status=Document.Status.PROCESSING,
                lease_expires_at__isnull=True,
                updated_at__lt=stale_before,
            )
        )
        .update(
            status=Document.Status.PROCESSING,
            lease_owner=owner,
            lease_expires_at=now + timedelta(seconds=settings.INGEST_STALE_LEASE_SECONDS),
            updated_at=now,
        )
    )
    return Claim(generation, owner) if claimed == 1 else None


def _load_content(document: Document, claimed: Claim) -> bytes:
    if not document.file and document.source_uri.startswith(("http://", "https://")):
        body, content_type = fetch_url(
            document.source_uri, max_bytes=settings.INGEST_MAX_FILE_BYTES
        )
        if not document.format:
            document.format = detect_format(document.source_uri, content_type) or "html"
        name = PurePosixPath(document.source_uri.split("?")[0]).name or "page.html"
        document.file.save(name, ContentFile(body), save=False)
        updated = Document.objects.filter(
            pk=document.pk, generation=claimed.generation, lease_owner=claimed.owner
        ).update(file=document.file.name, format=document.format, updated_at=timezone.now())
        if updated != 1:
            document.file.delete(save=False)  # don't orphan the file we just wrote
            raise Superseded
        settle_url_bytes(document.pk, claimed.generation, len(body))
        return body
    with document.file.open("rb") as handle:
        content: bytes = handle.read()
        return content


def renew_lease(document_id: int, claimed: Claim) -> bool:
    """Renew only this worker's lease; False means it was reclaimed or superseded."""
    now = timezone.now()
    return bool(
        Document.objects.filter(
            pk=document_id,
            generation=claimed.generation,
            lease_owner=claimed.owner,
            status=Document.Status.PROCESSING,
        ).update(
            lease_expires_at=now + timedelta(seconds=settings.INGEST_STALE_LEASE_SECONDS),
            updated_at=now,
        )
    )


class LeaseHeartbeat:
    """Renew a lease while slow fetching/parsing/embedding runs off the request path."""

    def __init__(self, document_id: int, claimed: Claim, enabled: bool) -> None:
        self.document_id = document_id
        self.claimed = claimed
        self.enabled = enabled
        self.lost = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> LeaseHeartbeat:
        if self.enabled:
            interval = max(1.0, min(60.0, settings.INGEST_STALE_LEASE_SECONDS / 3))
            self._thread = threading.Thread(
                target=self._run, args=(interval,), name="ingestion-lease", daemon=True
            )
            self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _run(self, interval: float) -> None:
        try:
            while not self._stop.wait(interval):
                if not renew_lease(self.document_id, self.claimed):
                    self.lost.set()
                    return
        finally:
            close_old_connections()

    def check(self) -> None:
        if self.lost.is_set() or not renew_lease(self.document_id, self.claimed):
            raise Superseded


def _reusable_vectors(document_id: int, embedding_model: str) -> dict[str, list[float]]:
    """Stored vectors of the document's current chunks, keyed by their embedding input."""
    rows = Chunk.objects.filter(
        document_id=document_id, embedding_model=embedding_model
    ).values_list("document__published_title", "heading_path", "text", "embedding")
    return {with_header(title, path, text): list(vector) for title, path, text, vector in rows}


def _embed_all(
    embedder: EmbeddingProvider,
    texts: list[str],
    *,
    on_batch: Callable[[], None] | None = None,
) -> list[list[float]]:
    # Retry individual batches a few times in-process; if a batch keeps failing, the error
    # escapes to Celery, which retries the whole task later with a longer backoff.
    @retry(
        retry=retry_if_exception_type(TransientProviderError),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1, max=20),
        reraise=True,
    )
    def embed_batch(batch: list[str]) -> list[list[float]]:
        return embedder.embed_documents(batch)

    size = settings.EMBEDDING_BATCH_SIZE
    batches = [texts[start : start + size] for start in range(0, len(texts), size)]
    results: list[list[list[float]]] = [[] for _ in batches]
    workers = max(1, settings.EMBEDDING_CONCURRENCY)
    if workers == 1:  # no pool: embedder runs on the caller's thread, as before
        for i, batch in enumerate(batches):
            results[i] = embed_batch(batch)
            if on_batch:
                on_batch()
        return [vector for batch in results for vector in batch]
    # Workers only do HTTP; the lease renewal (DB) stays on this thread. At most `workers`
    # batches are in flight, so a superseded run stops after the batches already running.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        todo = iter(enumerate(batches))
        pending: dict[Future[list[list[float]]], int] = {}
        try:
            while True:
                while len(pending) < workers and (item := next(todo, None)):
                    pending[pool.submit(embed_batch, item[1])] = item[0]
                if not pending:
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    results[pending.pop(future)] = future.result()
                    if on_batch:
                        on_batch()
        except BaseException:
            # In-flight batches (at most `workers`) still finish when the pool exits; only
            # unstarted ones are cancelled.
            for future in pending:
                future.cancel()
            raise
    return [vector for batch in results for vector in batch]


def ingest_document(
    document_id: int,
    generation: int | None = None,
    *,
    embedder: EmbeddingProvider | None = None,
    count_tokens: TokenCounter | None = None,
    background_heartbeat: bool = False,
    on_claim: Callable[[Claim], None] | None = None,
) -> Result:
    """Run the pipeline for one document. Raises on failure; the caller decides on retries."""
    claimed = claim(document_id, generation)
    if claimed is None:
        logger.info("document %s not claimable (in progress elsewhere or gone)", document_id)
        return Result(Outcome.SKIPPED)
    if on_claim:
        on_claim(claimed)
    try:
        return _ingest_claimed(document_id, claimed, embedder, count_tokens, background_heartbeat)
    except Superseded:
        logger.info("document %s superseded by a newer submission; dropping work", document_id)
        return Result(Outcome.SUPERSEDED)
    except Exception:
        if Document.objects.filter(pk=document_id).exists():
            raise
        # Deleted mid-run (its file may be gone too): nothing to fail or retry.
        logger.info("document %s deleted while ingesting; dropping work", document_id)
        return Result(Outcome.SUPERSEDED)


def _ingest_claimed(
    document_id: int,
    claimed: Claim,
    embedder: EmbeddingProvider | None,
    count_tokens: TokenCounter | None,
    background_heartbeat: bool,
) -> Result:
    generation = claimed.generation
    document = Document.objects.get(pk=document_id)
    fenced = Document.objects.filter(
        pk=document_id, generation=generation, lease_owner=claimed.owner
    )
    if not fenced.update(attempts=F("attempts") + 1, updated_at=timezone.now()):
        raise Superseded
    document.attempts += 1
    embedder = embedder or get_embedding_provider()

    monitor = LeaseHeartbeat(document_id, claimed, background_heartbeat)
    with monitor:
        content = _load_content(document, claimed)  # may detect the format of a fetched URL
        monitor.check()
        spec = chunk_spec(document.format)
        if len(content) > settings.INGEST_MAX_FILE_BYTES:
            raise ParseError(f"File is larger than {settings.INGEST_MAX_FILE_BYTES} bytes")

        digest = fingerprint(
            content,
            embedder,
            spec,
            title=document.title,
            source_url=document.source_url,
            valid_as_of=document.valid_as_of,
        )
        if digest == document.ingested_fingerprint:
            if not fenced.update(
                status=Document.Status.READY,
                error="",
                lease_owner=None,
                lease_expires_at=None,
                published_generation=generation,
                published_title=document.title,
                published_valid_as_of=document.valid_as_of,
                published_at=document.ingested_at or timezone.now(),
                submitted_fingerprint=digest,
                updated_at=timezone.now(),
            ):
                raise Superseded
            logger.info("document %s unchanged; skipping", document_id)
            return Result(Outcome.UNCHANGED, document.chunk_count)

        parsed = parse_document(
            content, document.format, fallback_title=PurePosixPath(document.file.name or "").stem
        )
        if len(parsed.sections) > settings.INGEST_MAX_SECTIONS_PER_DOCUMENT:
            raise ParseError("Document has too many sections")
        drafts = chunk_sections(parsed.sections, spec, count_tokens)
        if len(drafts) > settings.INGEST_MAX_CHUNKS_PER_DOCUMENT:
            raise ParseError("Document produces too many chunks")
        title = (document.title or parsed.title)[:500]
        if title != document.title:  # the title ingestion is about to set is part of the identity
            digest = fingerprint(
                content,
                embedder,
                spec,
                title=title,
                source_url=document.source_url,
                valid_as_of=document.valid_as_of,
            )

        # Charge once per generation before paid calls, including chunks that reuse vectors.
        charge_chunks(document_id, generation, len(drafts))

        inputs = [with_header(title, draft.heading_path, draft.text) for draft in drafts]
        reusable = _reusable_vectors(document_id, f"{embedder.name}:{embedder.model}")
        missing = [text for text in dict.fromkeys(inputs) if text not in reusable]
        fresh = dict(
            zip(missing, _embed_all(embedder, missing, on_batch=monitor.check), strict=True)
        )
        vectors = [reusable.get(text) or fresh[text] for text in inputs]
        monitor.check()

    with transaction.atomic():
        # Serialise chunk swaps for the same document (e.g. a re-upload during ingestion).
        if not fenced.select_for_update().first():
            raise Superseded
        Chunk.objects.filter(document_id=document_id).delete()
        Chunk.objects.bulk_create(
            Chunk(
                document_id=document_id,
                ordinal=ordinal,
                heading_path=draft.heading_path[:1000],
                article=draft.article,
                text=draft.text,
                token_count=draft.token_count,
                source_url=_with_anchor(document.source_url, draft.anchor, document.format),
                embedding=vector,
                embedding_model=f"{embedder.name}:{embedder.model}",
            )
            for ordinal, (draft, vector) in enumerate(zip(drafts, vectors, strict=True))
        )
        # Same transaction and fence as the publish: no chunk is ever visible without its vector.
        # Collection is NULL only for rows written by pre-collections code.
        collection = document.collection
        update_search_vectors(document_id, collection.language if collection else "english")
        now = timezone.now()
        published = fenced.update(
            title=title,
            status=Document.Status.READY,
            error="",
            chunk_count=len(drafts),
            ingested_fingerprint=digest,
            submitted_fingerprint=digest,
            ingested_at=now,
            published_generation=generation,
            published_title=title,
            published_valid_as_of=document.valid_as_of,
            published_at=now,
            lease_owner=None,
            lease_expires_at=None,
            updated_at=now,
        )
        if published != 1:
            raise Superseded
    logger.info("document %s ingested: %d chunks", document_id, len(drafts))
    return Result(Outcome.INGESTED, len(drafts))


def _with_anchor(url: str, anchor: str, fmt: str) -> str:
    if not url or not anchor:
        return url
    if fmt in (Document.Format.AKN, Document.Format.CONSTITUTION):  # Normattiva URN suffix
        return f"{url}{anchor}"
    return f"{url.split('#')[0]}#{anchor}"


def mark_failed(document_id: int, generation: int, error: str, *, lease_owner: uuid.UUID) -> None:
    Document.objects.filter(pk=document_id, generation=generation, lease_owner=lease_owner).update(
        status=Document.Status.FAILED,
        error=error[:4000],
        lease_owner=None,
        lease_expires_at=None,
        updated_at=timezone.now(),
    )


def requeue(document_id: int, generation: int, error: str, *, lease_owner: uuid.UUID) -> None:
    Document.objects.filter(pk=document_id, generation=generation, lease_owner=lease_owner).update(
        status=Document.Status.QUEUED,
        error=error[:4000],
        lease_owner=None,
        lease_expires_at=None,
        updated_at=timezone.now(),
    )
