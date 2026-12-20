"""Delete files under documents/ that no Document references and that are over 24 h old."""

from __future__ import annotations

import logging
from argparse import ArgumentParser
from datetime import timedelta
from typing import Any

from django.core.files.storage import default_storage
from django.core.management.base import BaseCommand
from django.utils import timezone

from documents.models import Document

logger = logging.getLogger(__name__)

MIN_AGE = timedelta(hours=24)  # covers files saved just before their row commits


def _walk(prefix: str) -> list[str]:
    dirs, files = default_storage.listdir(prefix)
    found = [f"{prefix}/{f}" for f in files]
    for d in dirs:
        found += _walk(f"{prefix}/{d}")
    return found


class Command(BaseCommand):
    help = "Delete unreferenced files under documents/ older than 24 hours."

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument("--dry-run", action="store_true", help="List, don't delete.")

    def handle(self, *args: Any, **options: Any) -> None:
        # Any status counts as a reference. Read first, so a later upload can't be misjudged.
        referenced = set(Document.objects.values_list("file", flat=True))
        cutoff = timezone.now() - MIN_AGE
        count = size = 0
        for name in _walk("documents") if default_storage.exists("documents") else []:
            if name in referenced or default_storage.get_modified_time(name) >= cutoff:
                continue
            n = default_storage.size(name)
            if options["dry_run"]:
                self.stdout.write(name)
            else:
                default_storage.delete(name)
            count += 1
            size += n
        verb = "would delete" if options["dry_run"] else "deleted"
        logger.info("orphan sweep %s %d files, %d bytes", verb, count, size)
        self.stdout.write(f"{verb} {count} files, {size} bytes")
