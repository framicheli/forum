"""Requeue every document that has chunks embedded by a model other than the current one."""

from __future__ import annotations

from typing import Any

from django.core.management.base import BaseCommand
from django.db import transaction

from documents.models import Chunk, Document
from documents.services import resubmit
from providers import get_embedding_provider


class Command(BaseCommand):
    help = "Re-embed documents whose chunks come from a different embedding model."

    def handle(self, *args: Any, **options: Any) -> None:
        e = get_embedding_provider()
        stale = (
            Chunk.objects.exclude(embedding_model=f"{e.name}:{e.model}")
            .values_list("document_id", flat=True)
            .distinct()
        )
        count = 0
        for pk in list(stale):
            with transaction.atomic():
                document = Document.objects.select_for_update().get(pk=pk)
                resubmit(document)
            count += 1
        self.stdout.write(f"Queued {count} document(s) for re-embedding.")
