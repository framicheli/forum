"""Erase key-linked telemetry and credentials after revocation and request drain."""

from __future__ import annotations

from typing import Any

from django.core.management.base import BaseCommand, CommandError, CommandParser
from django.db import transaction
from django.db.models import Q

from accounts.audit import record_audit
from accounts.models import ApiKey, AuditEvent, DailyTokenUsage, TokenReservation
from documents.models import IngestionReservation, KeyIngestionUsage
from query.models import QueryLog


class Command(BaseCommand):
    help = "Erase one API key and its telemetry. Revoke and drain the key before running this."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("--key-hash", required=True, help="Full lowercase SHA-256 key hash.")
        parser.add_argument("--yes", action="store_true", help="Confirm irreversible deletion.")
        parser.add_argument("--dry-run", action="store_true")

    def handle(self, *args: Any, **options: Any) -> None:
        key_hash = options["key_hash"]
        if len(key_hash) != 64 or any(c not in "0123456789abcdef" for c in key_hash):
            raise CommandError("--key-hash must be 64 lowercase hexadecimal characters")
        if not options["dry_run"] and not options["yes"]:
            raise CommandError("Pass --yes to confirm erasure, or --dry-run to count rows")
        key = ApiKey.objects.filter(key_hash=key_hash).first()
        logs = QueryLog.objects.filter(Q(key_hash=key_hash) | Q(key_hash="", key_id=key_hash[:12]))
        targets = {
            "query_logs": logs.count(),
            "daily_token_usage": DailyTokenUsage.objects.filter(key_hash=key_hash).count(),
            "token_reservations": TokenReservation.objects.filter(key_hash=key_hash).count(),
            "ingestion_usage": KeyIngestionUsage.objects.filter(key_hash=key_hash).count(),
            "ingestion_reservations": IngestionReservation.objects.filter(
                key_hash=key_hash
            ).count(),
            "api_keys": int(key is not None),
        }
        self.stdout.write(" ".join(f"{name}={count}" for name, count in targets.items()))
        if options["dry_run"]:
            return

        with transaction.atomic():
            # Re-check/deactivate under the transaction; management revocation should already have
            # stopped new requests. The runbook's drain prevents in-flight settlement afterwards.
            ApiKey.objects.filter(key_hash=key_hash).update(is_active=False)
            logs.delete()
            DailyTokenUsage.objects.filter(key_hash=key_hash).delete()
            TokenReservation.objects.filter(key_hash=key_hash).delete()
            KeyIngestionUsage.objects.filter(key_hash=key_hash).delete()
            IngestionReservation.objects.filter(key_hash=key_hash).delete()
            related_audits = AuditEvent.objects.filter(actor_key_id=key_hash[:12])
            if key is not None:
                related_audits = related_audits | AuditEvent.objects.filter(
                    target_type="api_key", target_id=str(key.pk)
                )
            related_audits.update(actor_key_id="", metadata={"redacted": True})
            record_audit(
                "privacy.erase_api_key",
                actor=AuditEvent.Actor.MANAGEMENT,
                target_type="api_key",
                target_id=key.pk if key is not None else "unknown",
                metadata={"redacted": True},
                request_id="",
            )
            if key is not None:
                key.delete()
        self.stdout.write("erased key-linked telemetry and credential")
