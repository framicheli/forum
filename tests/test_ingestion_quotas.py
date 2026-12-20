from __future__ import annotations

import threading
from datetime import timedelta
from unittest import mock

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import close_old_connections
from django.test import Client
from django.utils import timezone

from documents.models import (
    CollectionIngestionUsage,
    Document,
    IngestionReservation,
    KeyIngestionUsage,
)
from documents.quotas import (
    IngestionQuotaExceeded,
    charge_chunks,
    cleanup_reservations,
    reserve_submission,
    settle_url_bytes,
)

pytestmark = pytest.mark.django_db


@pytest.fixture(autouse=True)
def no_enqueue():
    # One patch per test, not nested patches racing in the concurrency test's worker threads.
    with mock.patch("documents.services.publish_ingestion"):
        yield


def upload(client, plaintext=None, key="a"):
    file = SimpleUploadedFile(f"{key}.md", b"# Title\n\nsome text")
    headers = {"HTTP_AUTHORIZATION": f"Bearer {plaintext}"} if plaintext else {}
    return client.post("/api/documents/", {"file": file, "key": key}, **headers)


def test_daily_key_quota_rejects_atomically_and_rolls_back(client, make_api_key, settings):
    settings.INGEST_DAILY_DOCUMENTS_PER_KEY = 1
    key = make_api_key("quota-key", write=["uploads"])
    assert upload(client, key.name.removeprefix("test-"), "a").status_code == 202
    response = upload(client, key.name.removeprefix("test-"), "b")
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "ingestion_quota_exceeded"
    assert Document.objects.count() == 1
    assert KeyIngestionUsage.objects.get().documents == 1


def test_collection_quota_is_shared_between_api_keys(client, make_api_key, settings):
    settings.INGEST_DAILY_DOCUMENTS_PER_COLLECTION = 1
    first = make_api_key("quota-one", write=["uploads"])
    second = make_api_key("quota-two", write=["uploads"])
    assert upload(client, first.name.removeprefix("test-"), "a").status_code == 202
    assert upload(client, second.name.removeprefix("test-"), "b").status_code == 429
    assert CollectionIngestionUsage.objects.get().documents == 1


def test_url_byte_reservation_settles_to_actual_download(make_document, settings):
    settings.INGEST_DAILY_BYTES_PER_KEY = 100
    document = make_document("content")
    reserve_submission(document, key_hash="key", bytes_reserved=80, is_url=True)
    generation = document.generation + 1
    settle_url_bytes(document.pk, generation, 30)
    settle_url_bytes(document.pk, generation, 30)  # idempotent
    assert KeyIngestionUsage.objects.get().bytes == 30
    reservation = IngestionReservation.objects.get()
    assert (reservation.bytes_reserved, reservation.bytes_actual) == (80, 30)


def test_chunks_are_charged_once_per_generation(make_document):
    document = make_document("content")
    reserve_submission(document, key_hash="key", bytes_reserved=10, is_url=False)
    generation = document.generation + 1
    charge_chunks(document.pk, generation, 12)
    charge_chunks(document.pk, generation, 12)
    assert KeyIngestionUsage.objects.get().chunks == 12
    assert CollectionIngestionUsage.objects.get().chunks == 12


def test_chunk_quota_rejection_charges_neither_scope(make_document, settings):
    settings.INGEST_DAILY_CHUNKS_PER_COLLECTION = 5
    document = make_document("content")
    reserve_submission(document, key_hash="key", bytes_reserved=10, is_url=False)
    with pytest.raises(IngestionQuotaExceeded):
        charge_chunks(document.pk, document.generation + 1, 6)
    assert KeyIngestionUsage.objects.get().chunks == 0
    assert CollectionIngestionUsage.objects.get().chunks == 0


def test_old_completed_reservations_are_cleaned_but_pending_ones_remain(make_document):
    completed = make_document("one", uri="upload:completed")
    pending = make_document("two", uri="upload:pending")
    reserve_submission(completed, key_hash="key", bytes_reserved=10, is_url=False)
    reserve_submission(pending, key_hash="key", bytes_reserved=10, is_url=True)
    Document.objects.filter(pk=completed.pk).update(status=Document.Status.READY)
    IngestionReservation.objects.update(created_at=timezone.now() - timedelta(days=31))

    assert cleanup_reservations() == 1
    assert not IngestionReservation.objects.filter(document=completed).exists()
    assert IngestionReservation.objects.filter(document=pending).exists()


@pytest.mark.django_db(transaction=True, serialized_rollback=True)
def test_concurrent_submissions_cannot_exceed_quota(make_api_key, settings):
    settings.INGEST_DAILY_DOCUMENTS_PER_KEY = 1
    key = make_api_key("quota-concurrent", write=["uploads"])
    plaintext = key.name.removeprefix("test-")
    start = threading.Barrier(2)
    outcomes: list[int] = []

    def submit(name):
        try:
            client = Client()
            start.wait()
            outcomes.append(upload(client, plaintext, name).status_code)
        finally:
            close_old_connections()

    threads = [threading.Thread(target=submit, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == [202, 429]
    assert Document.objects.count() == 1
    assert KeyIngestionUsage.objects.get().documents == 1
