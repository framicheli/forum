"""Fill Chunk.search_vector for rows ingested before the full-text leg existed."""

from __future__ import annotations

from typing import Any

from django.core.management.base import BaseCommand, CommandParser
from django.db import transaction

from documents.ingestion import update_search_vectors
from documents.models import Chunk


class Command(BaseCommand):
    help = "Compute search_vector for chunks that lack it (--all recomputes every chunk)."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("--all", action="store_true", help="Recompute even filled vectors.")

    def handle(self, *args: Any, **options: Any) -> None:
        chunks = Chunk.objects.all()
        if not options["all"]:
            chunks = chunks.filter(search_vector__isnull=True)
        # order_by(): the default ordering would defeat distinct() (one row per chunk).
        pairs = (
            chunks.order_by()
            .values_list("document_id", "document__collection__language")
            .distinct()
        )
        count = 0
        for document_id, language in list(pairs):  # one short transaction per document
            with transaction.atomic():
                update_search_vectors(
                    document_id, language or "english", only_missing=not options["all"]
                )
            count += 1
        self.stdout.write(f"Updated {count} document(s).")
