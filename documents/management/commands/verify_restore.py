"""Post-restore invariants for database, media and representative retrieval."""

from __future__ import annotations

import json
from typing import Any

from django.core.files.storage import default_storage
from django.core.management.base import BaseCommand, CommandError, CommandParser
from django.db import connection
from django.db.migrations.executor import MigrationExecutor
from django.db.models import Count

from documents.models import Chunk, Collection, Document
from providers import get_embedding_provider
from query.retrieval import vector_search


class Command(BaseCommand):
    help = "Verify a restored corpus before routing traffic to it."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("--require-documents", action="store_true")
        parser.add_argument("--query", help="Run a representative read-only vector retrieval.")
        parser.add_argument(
            "--collection",
            action="append",
            default=[],
            help="Collection slug for --query; repeat or omit to search every collection.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        failures: list[str] = []
        pending = MigrationExecutor(connection).migration_plan(
            MigrationExecutor(connection).loader.graph.leaf_nodes()
        )
        if pending:
            failures.append(f"{len(pending)} unapplied migrations")

        documents = list(
            Document.objects.annotate(actual_chunks=Count("chunks")).values(
                "id", "status", "chunk_count", "actual_chunks", "published_generation", "file"
            )
        )
        chunks = Chunk.objects.count()
        if options["require_documents"] and not any(
            d["status"] == Document.Status.READY for d in documents
        ):
            failures.append("no READY documents")
        if options["require_documents"] and not chunks:
            failures.append("no chunks")
        incoherent = [
            d["id"]
            for d in documents
            if (d["status"] == Document.Status.READY and d["published_generation"] is None)
            or d["chunk_count"] != d["actual_chunks"]
        ]
        if incoherent:
            failures.append(f"incoherent document/chunk rows: {incoherent[:20]}")
        unpublished_chunks = Chunk.objects.filter(
            document__published_generation__isnull=True
        ).count()
        if unpublished_chunks:
            failures.append(f"{unpublished_chunks} chunks belong to unpublished snapshots")

        missing_media: list[int] = []
        unreadable_media: list[int] = []
        for document in documents:
            if not document["file"]:
                continue
            name = document["file"]
            if not default_storage.exists(name):
                missing_media.append(document["id"])
                continue
            try:
                with default_storage.open(name, "rb") as source:
                    source.read(1)
            except OSError:
                unreadable_media.append(document["id"])
        if missing_media:
            failures.append(f"missing media for documents: {missing_media[:20]}")
        if unreadable_media:
            failures.append(f"unreadable media for documents: {unreadable_media[:20]}")

        retrieval_hits = None
        if options["query"]:
            slugs = set(options["collection"])
            collections = list(Collection.objects.all())
            if missing := slugs - {c.slug for c in collections}:
                failures.append(f"unknown query collections: {sorted(missing)}")
            else:
                selected = [c for c in collections if not slugs or c.slug in slugs]
                embedder = get_embedding_provider()
                hits = vector_search(
                    embedder.embed_query(options["query"]),
                    5,
                    embedding_model=f"{embedder.name}:{embedder.model}",
                    collection_ids=[c.pk for c in selected],
                )
                retrieval_hits = len(hits)
                if not hits:
                    failures.append("representative retrieval returned no chunks")

        report = {
            "status": "failed" if failures else "ok",
            "documents": len(documents),
            "ready_documents": sum(d["status"] == Document.Status.READY for d in documents),
            "chunks": chunks,
            "missing_media": len(missing_media),
            "retrieval_hits": retrieval_hits,
            "failures": failures,
        }
        self.stdout.write(json.dumps(report, sort_keys=True))
        if failures:
            raise CommandError("restore verification failed")
