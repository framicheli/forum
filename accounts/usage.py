"""Transactional token-budget reservations with conservative crash recovery."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, date, timedelta

from django.conf import settings
from django.db import transaction
from django.db.models import F, Sum
from django.utils import timezone

from query.usage import ModelUsage, Operation

from .models import ApiKey, DailyTokenUsage, TokenReservation

logger = logging.getLogger(__name__)


class QuotaExceeded(Exception):
    """The key's daily used + reserved tokens cannot cover this call."""


class BudgetUnavailable(Exception):
    """The authoritative budget store failed before a paid call."""


def _today() -> date:
    return timezone.now().astimezone(UTC).date()


def over_budget(key: ApiKey) -> bool:
    if key.daily_token_budget is None:
        return False
    totals = DailyTokenUsage.objects.filter(key_hash=key.key_hash, day=_today()).aggregate(
        used=Sum("used_tokens"), reserved=Sum("reserved_tokens")
    )
    return (totals["used"] or 0) + (totals["reserved"] or 0) >= key.daily_token_budget


def _reserve(key_hash: str, tokens: int, budget: int, operation: str) -> uuid.UUID:
    now = timezone.now()
    day = _today()
    reservation_id = uuid.uuid4()
    try:
        with transaction.atomic():
            usage, _ = DailyTokenUsage.objects.select_for_update().get_or_create(
                key_hash=key_hash, day=day
            )
            if usage.used_tokens + usage.reserved_tokens + tokens > budget:
                raise QuotaExceeded
            TokenReservation.objects.create(
                id=reservation_id,
                key_hash=key_hash,
                day=day,
                tokens=tokens,
                expires_at=now + timedelta(seconds=settings.TOKEN_RESERVATION_TTL_SECONDS),
            )
            DailyTokenUsage.objects.filter(pk=usage.pk).update(
                reserved_tokens=F("reserved_tokens") + tokens
            )
    except QuotaExceeded:
        raise
    except Exception as exc:
        raise BudgetUnavailable(f"could not reserve {operation} tokens") from exc
    return reservation_id


def _settle(reservation_id: uuid.UUID, actual_tokens: int) -> None:
    """Settle once; concurrent calls and the expiry reconciler are idempotent."""
    reservation = (
        TokenReservation.objects.filter(pk=reservation_id)
        .only("key_hash", "day", "tokens", "settled_at")
        .first()
    )
    if reservation is None or reservation.settled_at is not None:
        return
    with transaction.atomic():
        DailyTokenUsage.objects.select_for_update().get_or_create(
            key_hash=reservation.key_hash, day=reservation.day
        )
        locked = TokenReservation.objects.select_for_update().filter(pk=reservation_id).first()
        if locked is None or locked.settled_at is not None:
            return
        DailyTokenUsage.objects.filter(key_hash=locked.key_hash, day=locked.day).update(
            used_tokens=F("used_tokens") + actual_tokens,
            reserved_tokens=F("reserved_tokens") - locked.tokens,
        )
        TokenReservation.objects.filter(pk=locked.pk).update(
            actual_tokens=actual_tokens, settled_at=timezone.now()
        )


def reconcile_expired_reservations() -> int:
    """Charge crashed calls in full and bound settled-row growth (1000 rows per run)."""
    now = timezone.now()
    expired = list(
        TokenReservation.objects.filter(settled_at__isnull=True, expires_at__lt=now).values_list(
            "pk", "tokens"
        )[:1000]
    )
    for reservation_id, tokens in expired:
        _settle(reservation_id, tokens)
    cutoff = now - timedelta(days=settings.TOKEN_RESERVATION_RETENTION_DAYS)
    old_ids = list(
        TokenReservation.objects.filter(settled_at__lt=cutoff).values_list("pk", flat=True)[:1000]
    )
    if old_ids:
        TokenReservation.objects.filter(pk__in=old_ids).delete()
    return len(expired)


@dataclass(slots=True)
class _Pending:
    id: uuid.UUID
    operation: Operation
    usage: ModelUsage | None = None


class TokenBudgetTracker:
    """Request-local reservation registry that survives LangGraph node failures."""

    def __init__(self, key_hash: str = "", daily_budget: int | None = None) -> None:
        self.key_hash = key_hash
        self.daily_budget = daily_budget
        self._pending: list[_Pending] = []
        self._finished = False

    def reserve(
        self,
        operation: Operation,
        *,
        input_tokens: int,
        max_output_tokens: int,
    ) -> None:
        if not self.key_hash or self.daily_budget is None or self._finished:
            return
        amount = input_tokens + max_output_tokens
        reservation_id = _reserve(self.key_hash, amount, self.daily_budget, operation)
        self._pending.append(_Pending(reservation_id, operation))

    def record(self, usage: ModelUsage) -> None:
        for pending in reversed(self._pending):
            if pending.operation == usage.operation and pending.usage is None:
                pending.usage = usage
                return

    def finish(self) -> None:
        """Settle recorded calls to actual usage and release unused reservations.

        Settlement failures leave the reservation for the expiry reconciler, which conservatively
        charges the maximum. They never turn an already-generated answer into an API failure.
        """
        if self._finished:
            return
        self._finished = True
        for pending in self._pending:
            actual = 0
            if pending.usage is not None:
                actual = pending.usage.input_tokens + pending.usage.output_tokens
            try:
                _settle(pending.id, actual)
            except Exception:
                logger.exception("could not settle token reservation %s", pending.id)
