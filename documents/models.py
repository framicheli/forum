from __future__ import annotations

from django.conf import settings
from django.contrib.postgres.indexes import GinIndex
from django.contrib.postgres.search import SearchVectorField
from django.db import models
from pgvector.django import HnswIndex, VectorField


class Collection(models.Model):
    """A corpus with its own language, access rules and answer-safety policy."""

    class Language(models.TextChoices):
        ITALIAN = "italian"
        ENGLISH = "english"

    slug = models.SlugField(unique=True)
    name = models.CharField(max_length=200)
    # Postgres text-search config (used by hybrid retrieval).
    language = models.CharField(max_length=16, choices=Language.choices)
    public = models.BooleanField(default=False)
    disclaimer = models.TextField(blank=True)

    class GroundingPolicy(models.TextChoices):
        WARN = "warn"  # return the answer with grounded=false
        REFUSE = "refuse"  # replace an uncited answer with a refusal
        RETRY = "retry"  # one stricter regeneration, then refuse

    # Strictest selected collection wins when a query spans multiple collections.
    grounding_policy = models.CharField(
        max_length=8, choices=GroundingPolicy.choices, default=GroundingPolicy.WARN
    )

    def __str__(self) -> str:
        return self.slug


LANGUAGES = frozenset(Collection.Language.values)  # allowlist: valid Postgres text-search configs


class Document(models.Model):
    class Status(models.TextChoices):
        QUEUED = "queued"
        PROCESSING = "processing"
        READY = "ready"
        FAILED = "failed"
        WITHDRAWN = "withdrawn"

    class Format(models.TextChoices):
        MARKDOWN = "markdown"
        HTML = "html"
        RST = "rst"
        PDF = "pdf"
        TEXT = "text"
        AKN = "akn", "Akoma Ntoso"
        CONSTITUTION = "constitution", "Normattiva Constitution snapshot"

    # Stable identity of the source: "upload:<name>", a URL, or a Normattiva URN.
    # Re-submitting the same source updates this row instead of creating a duplicate.
    source_uri = models.CharField(max_length=1000)
    # Older writers can omit the collection during a rolling deployment.
    collection = models.ForeignKey(Collection, null=True, on_delete=models.PROTECT)
    # Curated short slug of a Normattiva code (e.g. "cc"), set by seed_normattiva.
    code = models.CharField(max_length=32, blank=True)
    # In-force ("vigenza") date of the text, from the Normattiva file name; None when unknown.
    # These fields describe the desired submission. Retrieval uses the published snapshot below.
    valid_as_of = models.DateField(null=True)
    # Public link shown in citations (may differ from source_uri, e.g. normattiva.it).
    source_url = models.URLField(max_length=1000, blank=True)
    title = models.CharField(max_length=500, blank=True)
    format = models.CharField(max_length=16, choices=Format.choices)
    file = models.FileField(upload_to="documents/%Y/%m/", blank=True)

    status = models.CharField(
        max_length=16, choices=Status.choices, default=Status.QUEUED, db_index=True
    )
    error = models.TextField(blank=True)
    attempts = models.PositiveIntegerField(default=0)
    # Bumped on every (re)submission. Every write an ingestion worker makes is filtered on the
    # generation it claimed, so a superseded worker can never overwrite newer work.
    generation = models.PositiveIntegerField(default=1)
    # A generation fences resubmissions; the lease owner fences two workers claiming the same
    # generation after a lease expires. Every worker write must match both.
    lease_owner = models.UUIDField(null=True, blank=True)
    lease_expires_at = models.DateTimeField(null=True, blank=True)
    chunk_count = models.PositiveIntegerField(default=0)
    # sha256 of the raw bytes + embedding model + chunker settings of the last *successful*
    # ingestion. Equal fingerprint -> nothing to do (idempotent re-ingestion).
    ingested_fingerprint = models.CharField(max_length=64, blank=True)
    # Fingerprint of the desired submission, when the submitter can compute it (the seed jobs).
    # Prevents overlapping seeds from superseding an identical queued/processing generation.
    submitted_fingerprint = models.CharField(max_length=64, blank=True)
    ingested_at = models.DateTimeField(null=True, blank=True)

    # Metadata published atomically with the current chunks. During a re-ingestion (or after a
    # failed one), these still describe the old chunks instead of the not-yet-published file.
    published_generation = models.PositiveIntegerField(null=True, blank=True)
    published_title = models.CharField(max_length=500, blank=True)
    published_valid_as_of = models.DateField(null=True, blank=True)
    published_at = models.DateTimeField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["collection", "source_uri"], name="document_unique_source_per_collection"
            )
        ]

    def __str__(self) -> str:
        return self.title or self.source_uri


class Chunk(models.Model):
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="chunks")
    ordinal = models.PositiveIntegerField()
    heading_path = models.CharField(max_length=1000, blank=True)  # "QuerySet API > select_related"
    # Normalized article number (akn._anchor_number) for article-reference lookup.
    article = models.CharField(max_length=32, blank=True, db_default="")
    text = models.TextField()
    token_count = models.PositiveIntegerField()
    source_url = models.URLField(max_length=1000, blank=True)  # page URL + section anchor
    embedding = VectorField(dimensions=settings.EMBEDDING_DIM)
    embedding_model = models.CharField(max_length=200)
    # Full-text leg: heading (A) + text (B) in the collection language.
    search_vector = SearchVectorField(null=True)

    class Meta:
        ordering = ["document_id", "ordinal"]
        constraints = [
            models.UniqueConstraint(fields=["document", "ordinal"], name="chunk_unique_ordinal")
        ]
        indexes = [
            HnswIndex(
                name="chunk_embedding_hnsw",
                fields=["embedding"],
                m=16,
                ef_construction=64,
                opclasses=["vector_cosine_ops"],
            ),
            GinIndex(fields=["search_vector"], name="chunk_search_gin"),
            models.Index(fields=["article"], name="chunk_article_idx"),
        ]

    def __str__(self) -> str:
        return f"{self.document_id}#{self.ordinal}"


class KeyIngestionUsage(models.Model):
    """Daily submission work charged to one API key (empty hash = all anonymous callers)."""

    key_hash = models.CharField(max_length=64, blank=True)
    day = models.DateField()
    documents = models.PositiveBigIntegerField(default=0)
    bytes = models.PositiveBigIntegerField(default=0)
    chunks = models.PositiveBigIntegerField(default=0)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["key_hash", "day"], name="key_ingestion_usage_unique")
        ]

    def __str__(self) -> str:
        return f"{self.key_hash[:12] or 'anonymous'} {self.day}"


class CollectionIngestionUsage(models.Model):
    """Daily submission work charged to a collection, independent of the submitting key."""

    collection = models.ForeignKey(Collection, on_delete=models.CASCADE)
    day = models.DateField()
    documents = models.PositiveBigIntegerField(default=0)
    bytes = models.PositiveBigIntegerField(default=0)
    chunks = models.PositiveBigIntegerField(default=0)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["collection", "day"], name="collection_ingestion_unique"
            )
        ]

    def __str__(self) -> str:
        return f"{self.collection.slug} {self.day}"


class BackupStatus(models.Model):
    """Singleton status row written by ops/backup.sh and exposed to Prometheus."""

    id = models.PositiveSmallIntegerField(primary_key=True, default=1)
    status = models.CharField(max_length=8, choices=[("success", "success"), ("failed", "failed")])
    started_at = models.DateTimeField()
    completed_at = models.DateTimeField(auto_now=True)
    last_success_at = models.DateTimeField(null=True, blank=True)
    artifact = models.CharField(max_length=255, blank=True)
    bytes = models.PositiveBigIntegerField(default=0)
    sha256 = models.CharField(max_length=64, blank=True)
    error = models.TextField(blank=True)

    def __str__(self) -> str:
        return f"backup {self.status} at {self.completed_at:%Y-%m-%dT%H:%M:%SZ}"


class IngestionReservation(models.Model):
    """One API submission's conservative byte reservation and chunk-charge marker."""

    document = models.ForeignKey(Document, on_delete=models.CASCADE)
    generation = models.PositiveIntegerField()
    key_hash = models.CharField(max_length=64, blank=True)
    collection = models.ForeignKey(Collection, on_delete=models.PROTECT)
    day = models.DateField()
    bytes_reserved = models.PositiveBigIntegerField()
    bytes_actual = models.PositiveBigIntegerField(null=True, blank=True)
    chunks_charged = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    settled_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["document", "generation"], name="ingestion_reservation_unique"
            )
        ]

    def __str__(self) -> str:
        return f"{self.document_id}@{self.generation}"
