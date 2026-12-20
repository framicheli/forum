from __future__ import annotations

import threading
from datetime import timedelta

import pytest
from django.db import close_old_connections
from django.utils import timezone

from accounts.models import DailyTokenUsage, TokenReservation
from accounts.usage import (
    QuotaExceeded,
    TokenBudgetTracker,
    reconcile_expired_reservations,
)
from query.models import QueryLog
from query.usage import ModelUsage

from .test_query import indexed  # noqa: F401

pytestmark = pytest.mark.django_db


def test_reservation_settles_to_actual_usage(make_api_key):
    key = make_api_key("budget-actual")
    key.daily_token_budget = 1000
    tracker = TokenBudgetTracker(key.key_hash, key.daily_token_budget)
    tracker.reserve("generate", input_tokens=100, max_output_tokens=100)
    tracker.record(ModelUsage("generate", "m", 80, 20))
    tracker.finish()

    usage = DailyTokenUsage.objects.get(key_hash=key.key_hash)
    reservation = TokenReservation.objects.get(key_hash=key.key_hash)
    assert (usage.used_tokens, usage.reserved_tokens) == (100, 0)
    assert reservation.actual_tokens == 100
    assert reservation.settled_at is not None


def test_unrecorded_call_releases_its_reservation(make_api_key):
    key = make_api_key("budget-release")
    tracker = TokenBudgetTracker(key.key_hash, 1000)
    tracker.reserve("generate", input_tokens=100, max_output_tokens=100)
    tracker.finish()

    usage = DailyTokenUsage.objects.get(key_hash=key.key_hash)
    assert (usage.used_tokens, usage.reserved_tokens) == (0, 0)


def test_crashed_call_is_conservatively_charged_after_expiry(make_api_key):
    key = make_api_key("budget-crash")
    tracker = TokenBudgetTracker(key.key_hash, 1000)
    tracker.reserve("generate", input_tokens=100, max_output_tokens=100)
    TokenReservation.objects.update(expires_at=timezone.now() - timedelta(seconds=1))

    assert reconcile_expired_reservations() == 1
    usage = DailyTokenUsage.objects.get(key_hash=key.key_hash)
    assert (usage.used_tokens, usage.reserved_tokens) == (200, 0)


def test_settled_reservations_are_cleaned_up_after_retention(make_api_key, settings):
    settings.TOKEN_RESERVATION_RETENTION_DAYS = 7
    key = make_api_key("budget-cleanup")
    tracker = TokenBudgetTracker(key.key_hash, 1000)
    tracker.reserve("generate", input_tokens=10, max_output_tokens=10)
    tracker.record(ModelUsage("generate", "m", 5, 5))
    tracker.finish()
    reservation = TokenReservation.objects.get()
    TokenReservation.objects.filter(pk=reservation.pk).update(
        settled_at=timezone.now() - timedelta(days=8)
    )

    assert reconcile_expired_reservations() == 0
    assert not TokenReservation.objects.filter(pk=reservation.pk).exists()


@pytest.mark.django_db(transaction=True, serialized_rollback=True)
def test_concurrent_reservations_cannot_exceed_budget(make_api_key):
    key = make_api_key("budget-concurrent")
    start = threading.Barrier(2)
    attempted = threading.Barrier(2)
    outcomes: list[str] = []

    def attempt():
        tracker = TokenBudgetTracker(key.key_hash, 100)
        reserved = False
        try:
            start.wait()
            try:
                tracker.reserve("generate", input_tokens=40, max_output_tokens=20)
                reserved = True
                outcomes.append("reserved")
            except QuotaExceeded:
                outcomes.append("rejected")
            attempted.wait()
            if reserved:
                tracker.finish()
        finally:
            close_old_connections()

    threads = [threading.Thread(target=attempt) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["rejected", "reserved"]
    usage = DailyTokenUsage.objects.get(key_hash=key.key_hash)
    assert (usage.used_tokens, usage.reserved_tokens) == (0, 0)


@pytest.mark.usefixtures("indexed")
def test_budget_works_with_query_log_disabled(client, make_api_key, settings):
    key = make_api_key("budget-no-log", read=["uploads"])
    key.daily_token_budget = 1
    key.save()
    settings.QUERY_LOG_ENABLED = False
    settings.RAG_REQUIRE_API_KEY = True

    # The fixture's plaintext is deterministic and available from its name.
    plaintext = key.name.removeprefix("test-")
    response = client.post(
        "/api/query/",
        {"question": "Chi ha pari dignità sociale?"},
        content_type="application/json",
        HTTP_AUTHORIZATION=f"Bearer {plaintext}",
    )
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "quota_exceeded"
    assert not QueryLog.objects.exists()
