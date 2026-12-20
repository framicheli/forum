"""Plan B phase 2: administrative audit, privacy erasure/retention, restore verification."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from django.core.files.storage import default_storage
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import CommandError, call_command
from django.db import transaction
from django.utils import timezone

from accounts import tasks as account_tasks
from accounts.models import ApiKey, AuditEvent, DailyTokenUsage, hash_key
from documents.ingestion import ingest_document
from documents.models import BackupStatus, Document, KeyIngestionUsage
from documents.services import withdraw_document
from providers.fake import FakeChat
from query.models import QueryLog
from query.service import answer_question

from .conftest import RIGHTS_DOC, word_count
from .test_query import chunk, graph_with

pytestmark = pytest.mark.django_db

KEY = "operations-key-1"


def auth(key: str = KEY) -> dict[str, str]:
    return {"HTTP_AUTHORIZATION": f"Bearer {key}"}


def _log(request_id: str, *, key_hash: str = "", key_id: str = "", **extra) -> QueryLog:
    return QueryLog.objects.create(
        request_id=request_id, key_id=key_id, key_hash=key_hash, question="secret question",
        search_query="secret search", answer="secret answer", found=True, grounded=True,
        truncated=False, input_tokens=1, output_tokens=1, latency_ms=1.0, **extra,
    )  # fmt: skip


# --- audit -------------------------------------------------------------------------------------


def test_apikey_create_and_revoke_are_audited_without_key_material(collections, capsys):
    call_command("apikey", "create", "--name", "ops-audit", "--read", "uploads", "--budget", "100")
    plaintext = capsys.readouterr().out.strip()
    key = ApiKey.objects.get(name="ops-audit")
    created = AuditEvent.objects.get(action="api_key.create")
    assert (created.actor, created.target_id) == ("management", str(key.pk))
    assert created.metadata["read"] == ["uploads"]
    assert created.metadata["daily_token_budget"] == 100

    call_command("apikey", "revoke", "ops-audit")
    revoked = AuditEvent.objects.get(action="api_key.revoke")
    assert revoked.target_id == str(key.pk)
    for event in AuditEvent.objects.all():
        assert plaintext not in str(event.metadata)
        assert key.key_hash not in str(event.metadata)


def test_document_submit_and_delete_are_audited_with_actor(client, settings, make_api_key):
    settings.RAG_REQUIRE_API_KEY = True
    make_api_key(KEY, read=["uploads"], write=["uploads"])
    response = client.post(
        "/api/documents/", {"file": SimpleUploadedFile("n.md", b"# N\n\nHello.")}, **auth()
    )
    assert response.status_code == 202
    document_id = response.json()["id"]
    submitted = AuditEvent.objects.get(action="document.submit")
    assert (submitted.actor, submitted.actor_key_id) == ("api_key", hash_key(KEY)[:12])
    assert submitted.target_id == str(document_id)
    assert submitted.metadata["collection"] == "uploads"
    assert submitted.metadata["kind"] == "upload"
    assert submitted.request_id  # correlates with the X-Request-ID of the submission

    assert client.delete(f"/api/documents/{document_id}/", **auth()).status_code == 204
    deleted = AuditEvent.objects.get(action="document.delete")
    assert (deleted.target_id, deleted.actor_key_id) == (str(document_id), hash_key(KEY)[:12])


def test_rejected_submission_is_not_audited(client, settings, make_api_key):
    settings.RAG_REQUIRE_API_KEY = True
    make_api_key(KEY, read=["uploads"])  # no write grant
    response = client.post(
        "/api/documents/", {"file": SimpleUploadedFile("n.md", b"# N\n\nHi.")}, **auth()
    )
    assert response.status_code == 403
    assert not AuditEvent.objects.exists()


def test_withdrawal_is_audited_atomically(make_document):
    document = make_document("# A\n\nText.")
    with transaction.atomic():
        withdraw_document(document, "abrogated")
    event = AuditEvent.objects.get(action="document.withdraw")
    assert (event.actor, event.target_id) == ("system", str(document.pk))
    assert event.metadata["reason"] == "abrogated"

    other = make_document("# B\n\nText.", uri="upload:b.md")
    with pytest.raises(RuntimeError), transaction.atomic():
        withdraw_document(other, "rolled back")
        raise RuntimeError
    assert not AuditEvent.objects.filter(target_id=str(other.pk)).exists()


def test_purge_audit_log_respects_retention(settings):
    settings.AUDIT_LOG_RETENTION_DAYS = 30
    for name, days in [("fresh", 1), ("old", 31)]:
        event = AuditEvent.objects.create(
            actor="system", action=name, target_type="t", target_id="1"
        )
        AuditEvent.objects.filter(pk=event.pk).update(
            created_at=timezone.now() - timedelta(days=days)
        )
    call_command("purge_audit_log", dry_run=True)
    assert AuditEvent.objects.count() == 2
    call_command("purge_audit_log")
    assert list(AuditEvent.objects.values_list("action", flat=True)) == ["fresh"]


def test_purge_audit_log_task_calls_command(monkeypatch):
    calls = []
    monkeypatch.setattr(account_tasks, "call_command", lambda *a, **k: calls.append(a))
    account_tasks.purge_audit_log()
    assert calls == [("purge_audit_log",)]


# --- privacy -----------------------------------------------------------------------------------


def test_content_storage_off_logs_metadata_only(embedder, settings, client):
    settings.QUERY_LOG_STORE_CONTENT = False
    graph = graph_with([chunk(1)], FakeChat(reply=lambda _s, _m: "Use it [1]."), embedder)
    result = answer_question("Private question?", 3, graph=graph, collections=[])
    log = QueryLog.objects.get(request_id=result.request_id)
    assert (log.question, log.search_query, log.answer) == ("", "", "")
    assert (log.found, log.cited_chunk_ids) == (True, [1])

    response = client.post(
        f"/api/query/{result.request_id}/feedback/",
        {"rating": 1, "comment": "my private comment"},
        content_type="application/json",
    )
    assert response.status_code == 204
    log.refresh_from_db()
    assert (log.feedback, log.feedback_comment) == (1, "")


def test_purge_query_log_erase_content_scoped_to_one_key():
    target, other = "a" * 64, "b" * 64
    _log("mine", key_hash=target)
    _log("legacy", key_id=target[:12])  # pre-hash row identified only by the prefix
    _log("theirs", key_hash=other)

    call_command("purge_query_log", erase_content=True, key_hash=target, dry_run=True)
    assert QueryLog.objects.filter(question="").count() == 0
    call_command("purge_query_log", erase_content=True, key_hash=target)

    erased = QueryLog.objects.filter(question="", answer="", search_query="")
    assert set(erased.values_list("request_id", flat=True)) == {"mine", "legacy"}
    assert QueryLog.objects.get(request_id="theirs").answer == "secret answer"
    assert QueryLog.objects.count() == 3  # content scrub keeps the rows


def test_purge_query_log_rejects_malformed_key_hash():
    with pytest.raises(CommandError, match="64 lowercase"):
        call_command("purge_query_log", key_hash="ABC")


def test_purge_query_log_uses_configurable_feedback_retention(settings):
    settings.QUERY_LOG_RETENTION_DAYS = 30
    settings.QUERY_LOG_FEEDBACK_RETENTION_DAYS = 60
    for name, days in [("young-fb", 59), ("old-fb", 61)]:
        log = _log(name, feedback=1)
        QueryLog.objects.filter(pk=log.pk).update(created_at=timezone.now() - timedelta(days=days))
    call_command("purge_query_log")
    assert list(QueryLog.objects.values_list("request_id", flat=True)) == ["young-fb"]


def test_erase_key_data_requires_confirmation(make_api_key):
    key = make_api_key(KEY)
    with pytest.raises(CommandError, match="--yes"):
        call_command("erase_key_data", key_hash=key.key_hash)
    call_command("erase_key_data", key_hash=key.key_hash, dry_run=True)
    assert ApiKey.objects.filter(pk=key.pk).exists()


def test_erase_key_data_removes_key_and_telemetry_and_redacts_audit(make_api_key):
    key = make_api_key(KEY)
    survivor = make_api_key("operations-key-2")
    _log("mine", key_hash=key.key_hash)
    _log("legacy", key_id=key.key_hash[:12])
    _log("theirs", key_hash=survivor.key_hash)
    DailyTokenUsage.objects.create(key_hash=key.key_hash, day=date.today(), used_tokens=5)
    KeyIngestionUsage.objects.create(key_hash=key.key_hash, day=date.today(), documents=1)
    AuditEvent.objects.create(
        actor="api_key", actor_key_id=key.key_hash[:12], action="document.submit",
        target_type="document", target_id="9", metadata={"source_uri": "upload:private.md"},
    )  # fmt: skip

    call_command("erase_key_data", key_hash=key.key_hash, yes=True)

    assert not ApiKey.objects.filter(pk=key.pk).exists()
    assert ApiKey.objects.filter(pk=survivor.pk).exists()
    assert list(QueryLog.objects.values_list("request_id", flat=True)) == ["theirs"]
    assert not DailyTokenUsage.objects.filter(key_hash=key.key_hash).exists()
    assert not KeyIngestionUsage.objects.filter(key_hash=key.key_hash).exists()
    submitted = AuditEvent.objects.get(action="document.submit")
    assert (submitted.actor_key_id, submitted.metadata) == ("", {"redacted": True})
    assert AuditEvent.objects.filter(action="privacy.erase_api_key").count() == 1


# --- backups and restore verification ----------------------------------------------------------


def test_backup_metrics_before_any_attempt_and_after_failure(client):
    body = client.get("/metrics", REMOTE_ADDR="127.0.0.1").content.decode()
    assert "rag_backup_last_attempt_success -1.0" in body
    assert "rag_backup_last_success_timestamp_seconds 0.0" in body

    succeeded = timezone.now() - timedelta(days=1)
    BackupStatus.objects.create(
        status="failed", started_at=timezone.now(), last_success_at=succeeded
    )
    body = client.get("/metrics", REMOTE_ADDR="127.0.0.1").content.decode()
    assert "rag_backup_last_attempt_success 0.0" in body
    line = next(
        row for row in body.splitlines() if row.startswith("rag_backup_last_success_timestamp")
    )
    assert float(line.split()[1]) == pytest.approx(succeeded.timestamp())


@pytest.fixture
def ingested(make_document, embedder, settings) -> Document:
    settings.CHUNK_MIN_TOKENS = 5
    document: Document = make_document(RIGHTS_DOC, uri="upload:rights.md")
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)
    document.refresh_from_db()
    assert document.status == Document.Status.READY
    return document


def test_verify_restore_passes_on_a_coherent_corpus(ingested, capsys):
    call_command("verify_restore", require_documents=True, query="pari dignità sociale")
    out = capsys.readouterr().out
    assert '"status": "ok"' in out
    assert '"retrieval_hits": 0' not in out


def test_verify_restore_requires_documents_when_asked(db, collections):
    call_command("verify_restore")  # an empty restore is valid unless the drill demands data
    with pytest.raises(CommandError, match="verification failed"):
        call_command("verify_restore", require_documents=True)


def test_verify_restore_detects_missing_media(ingested, capsys):
    default_storage.delete(ingested.file.name)
    with pytest.raises(CommandError):
        call_command("verify_restore", require_documents=True)
    assert "missing media" in capsys.readouterr().out


def test_verify_restore_rejects_unknown_query_collection(ingested, capsys):
    with pytest.raises(CommandError):
        call_command("verify_restore", query="cache", collection=["nope"])
    assert "unknown query collections" in capsys.readouterr().out
