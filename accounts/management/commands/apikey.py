from __future__ import annotations

import secrets
from typing import Any

from django.core.management.base import BaseCommand, CommandError, CommandParser
from django.db import transaction
from django.db.models import Q

from accounts.audit import record_audit
from accounts.models import ApiKey, AuditEvent, hash_key
from documents.models import Collection


def _collections(slugs: str) -> list[Collection]:
    wanted = {s.strip() for s in slugs.split(",") if s.strip()}
    found = list(Collection.objects.filter(slug__in=wanted))
    if missing := wanted - {c.slug for c in found}:
        raise CommandError(f"Unknown collection(s): {', '.join(sorted(missing))}")
    return found


class Command(BaseCommand):
    help = "Create, revoke or list API keys."

    def add_arguments(self, parser: CommandParser) -> None:
        sub = parser.add_subparsers(dest="action", required=True)
        create = sub.add_parser("create", help="Create a key and print it (shown only once).")
        create.add_argument("--name", required=True)
        create.add_argument("--read", default="", help="Comma-separated collection slugs.")
        create.add_argument("--write", default="", help="Comma-separated collection slugs.")
        create.add_argument("--budget", type=int, default=None, help="Daily token budget.")
        revoke = sub.add_parser(
            "revoke",
            help="Deactivate the active key with this prefix or name.",
        )
        revoke.add_argument(
            "prefix",
            help="Key prefix (4+ chars) or exact name (`revoke -- -abc1` if it starts with -).",
        )
        sub.add_parser("list", help="List keys (never shows key material).")

    def handle(self, *args: Any, **options: Any) -> None:
        getattr(self, f"_{options['action']}")(**options)

    def _create(self, *, name: str, read: str, write: str, budget: int | None, **_: Any) -> None:
        readable, writable = _collections(read), _collections(write)
        plaintext = secrets.token_urlsafe(32)
        while plaintext.startswith("-"):
            plaintext = secrets.token_urlsafe(32)
        with transaction.atomic():
            key = ApiKey.objects.create(
                name=name,
                prefix=plaintext[:8],
                key_hash=hash_key(plaintext),
                daily_token_budget=budget,
            )
            key.read_collections.set(readable)
            key.write_collections.set(writable)
            record_audit(
                "api_key.create",
                actor=AuditEvent.Actor.MANAGEMENT,
                target_type="api_key",
                target_id=key.pk,
                metadata={
                    "name": name,
                    "prefix": key.prefix,
                    "read": sorted(c.slug for c in readable),
                    "write": sorted(c.slug for c in writable),
                    "daily_token_budget": budget,
                },
                request_id="",
            )
        self.stderr.write(f"Created {key}. Store this key now; it is not shown again:")
        self.stdout.write(plaintext)

    def _revoke(self, *, prefix: str, **_: Any) -> None:
        if len(prefix) < 4:
            raise CommandError("The prefix must be at least 4 characters.")
        matches = list(
            ApiKey.objects.filter(Q(prefix__startswith=prefix) | Q(name=prefix), is_active=True)
        )
        if not matches:
            raise CommandError(f"No active key with prefix {prefix!r}.")
        if len(matches) > 1:
            listed = ", ".join(
                f"{k.name} ({k.prefix}, created {k.created_at:%Y-%m-%d})" for k in matches
            )
            raise CommandError(f"Prefix {prefix!r} is ambiguous: {listed}")
        key = matches[0]
        with transaction.atomic():
            ApiKey.objects.filter(pk=key.pk).update(is_active=False)
            record_audit(
                "api_key.revoke",
                actor=AuditEvent.Actor.MANAGEMENT,
                target_type="api_key",
                target_id=key.pk,
                metadata={"name": key.name, "prefix": key.prefix},
                request_id="",
            )
        self.stdout.write(f"Revoked {key}.")

    def _list(self, **_: Any) -> None:
        keys = ApiKey.objects.prefetch_related("read_collections", "write_collections")
        for k in keys.order_by("created_at"):
            read = ",".join(sorted(c.slug for c in k.read_collections.all())) or "-"
            write = ",".join(sorted(c.slug for c in k.write_collections.all())) or "-"
            last = f"{k.last_used_at:%Y-%m-%d %H:%M}" if k.last_used_at else "never"
            self.stdout.write(
                f"{k.prefix}  {k.name}  {'active' if k.is_active else 'revoked'}  "
                f"read={read} write={write} budget={k.daily_token_budget or '-'} last_used={last}"
            )
