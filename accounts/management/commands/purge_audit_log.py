"""Bounded administrative-audit retention."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand
from django.utils import timezone

from accounts.models import AuditEvent

BATCH = 5000


class Command(BaseCommand):
    help = "Delete audit events older than AUDIT_LOG_RETENTION_DAYS."

    def add_arguments(self, parser: Any) -> None:
        parser.add_argument("--dry-run", action="store_true")

    def handle(self, *args: Any, **options: Any) -> None:
        expired = AuditEvent.objects.filter(
            created_at__lt=timezone.now() - timedelta(days=settings.AUDIT_LOG_RETENTION_DAYS)
        )
        if options["dry_run"]:
            self.stdout.write(f"would delete {expired.count()} rows")
            return
        total = 0
        while batch := list(expired.order_by("pk").values_list("pk", flat=True)[:BATCH]):
            total += AuditEvent.objects.filter(pk__in=batch).delete()[0]
        self.stdout.write(f"deleted {total} rows")
