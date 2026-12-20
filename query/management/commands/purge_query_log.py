"""Delete old QueryLog rows: QUERY_LOG_RETENTION_DAYS, or 365 days for rows with feedback."""

from __future__ import annotations

import logging
from argparse import ArgumentParser
from datetime import timedelta
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db.models import Q
from django.utils import timezone

from query.models import QueryLog

logger = logging.getLogger(__name__)

BATCH = 5000


class Command(BaseCommand):
    help = "Delete QueryLog rows past their retention period."

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument("--dry-run", action="store_true", help="Count, don't change rows.")
        parser.add_argument(
            "--key-hash",
            help="Limit to one full SHA-256 key hash (including matching legacy prefix-only rows).",
        )
        parser.add_argument(
            "--erase-content",
            action="store_true",
            help="Blank question/search/answer/comment content now, independent of row retention.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        key_hash = options["key_hash"] or ""
        if key_hash and (len(key_hash) != 64 or any(c not in "0123456789abcdef" for c in key_hash)):
            raise CommandError("--key-hash must be 64 lowercase hexadecimal characters")
        logs = QueryLog.objects.all()
        if key_hash:
            logs = logs.filter(Q(key_hash=key_hash) | Q(key_hash="", key_id=key_hash[:12]))
        if options["erase_content"]:
            content = logs.exclude(question="", search_query="", answer="", feedback_comment="")
            if options["dry_run"]:
                self.stdout.write(f"would erase content from {content.count()} rows")
                return
            total = 0
            while pks := list(content.order_by("pk").values_list("pk", flat=True)[:BATCH]):
                total += QueryLog.objects.filter(pk__in=pks).update(
                    question="", search_query="", answer="", feedback_comment=""
                )
            logger.info("query log content erased from %d rows", total)
            self.stdout.write(f"erased content from {total} rows")
            return

        now = timezone.now()
        expired = logs.filter(
            Q(
                feedback__isnull=True,
                created_at__lt=now - timedelta(days=settings.QUERY_LOG_RETENTION_DAYS),
            )
            | Q(
                feedback__isnull=False,
                created_at__lt=now - timedelta(days=settings.QUERY_LOG_FEEDBACK_RETENTION_DAYS),
            )
        )
        if options["dry_run"]:
            self.stdout.write(f"would delete {expired.count()} rows")
            return
        total = 0
        while True:  # small batches: no giant transaction or long lock
            batch = QueryLog.objects.filter(pk__in=expired.order_by("pk").values("pk")[:BATCH])
            deleted = batch.delete()[0]
            total += deleted
            if deleted < BATCH:
                break
        logger.info("query log purge deleted %d rows", total)
        self.stdout.write(f"deleted {total} rows")
