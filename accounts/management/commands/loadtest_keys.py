"""Create or revoke the throwaway API keys a real-provider load test runs with.

Many keys, not one: production per-key limits (RAG_QUERY_RATE, QUERY_MAX_CONCURRENT_PER_KEY) stay
in force, as they would with many real clients. Their daily token budgets add up to
``--total-token-budget``, which is the hard spending cap of the run: once spent, queries get
``429 quota_exceeded`` and no more provider calls are made.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any

from django.core.management.base import BaseCommand, CommandError, CommandParser
from django.db import transaction

from accounts.audit import record_audit
from accounts.models import ApiKey, AuditEvent, hash_key
from documents.models import Collection

PREFIX = "loadtest-"


class Command(BaseCommand):
    help = "Create (or revoke) load-test API keys whose budgets cap the run's total token spend."

    def add_arguments(self, parser: CommandParser) -> None:
        sub = parser.add_subparsers(dest="action", required=True)
        create = sub.add_parser("create")
        create.add_argument("--count", type=int, default=20)
        create.add_argument("--read", required=True, help="Comma-separated collection slugs.")
        create.add_argument(
            "--total-token-budget",
            type=int,
            required=True,
            help="Hard cap on tokens for the whole run, split evenly across the keys.",
        )
        create.add_argument("--out", required=True, help="File to write the keys to (mode 600).")
        sub.add_parser("revoke", help=f"Revoke every active key named {PREFIX}*.")

    def handle(self, *args: Any, **options: Any) -> None:
        if options["action"] == "revoke":
            with transaction.atomic():
                keys = list(ApiKey.objects.filter(name__startswith=PREFIX, is_active=True))
                ApiKey.objects.filter(pk__in=[k.pk for k in keys]).update(is_active=False)
                record_audit(
                    "loadtest.keys_revoke",
                    actor=AuditEvent.Actor.MANAGEMENT,
                    target_type="api_key",
                    target_id=f"{PREFIX}*",
                    metadata={"count": len(keys)},
                    request_id="",
                )
            self.stdout.write(f"revoked {len(keys)} load-test keys")
            return

        count, total = options["count"], options["total_token_budget"]
        if count < 1 or total < count:
            raise CommandError("--count must be >= 1 and --total-token-budget >= --count")
        slugs = [s for s in options["read"].split(",") if s]
        collections = list(Collection.objects.filter(slug__in=slugs))
        if missing := set(slugs) - {c.slug for c in collections}:
            raise CommandError(f"Unknown collections: {', '.join(sorted(missing))}")
        if ApiKey.objects.filter(name__startswith=PREFIX, is_active=True).exists():
            raise CommandError("Active load-test keys exist: run `loadtest_keys revoke` first")

        out = Path(options["out"])
        per_key = total // count
        plaintexts = [f"rag-lt-{secrets.token_urlsafe(32)}" for _ in range(count)]
        with transaction.atomic():
            run = secrets.token_hex(3)
            for i, plaintext in enumerate(plaintexts):
                key = ApiKey.objects.create(
                    name=f"{PREFIX}{run}-{i:03d}",
                    prefix=plaintext[:8],
                    key_hash=hash_key(plaintext),
                    daily_token_budget=per_key,
                )
                key.read_collections.set(collections)
            record_audit(
                "loadtest.keys_create",
                actor=AuditEvent.Actor.MANAGEMENT,
                target_type="api_key",
                target_id=f"{PREFIX}{run}-*",
                metadata={"count": count, "read": sorted(slugs), "total_token_budget": total},
                request_id="",
            )
        # Created 0600 from the start: the file never exists with wider permissions.
        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as handle:
            handle.write("\n".join(plaintexts) + "\n")
        self.stdout.write(
            f"created {count} keys ({PREFIX}{run}-*), {per_key} tokens/day each "
            f"({per_key * count} total), written to {out}"
        )
