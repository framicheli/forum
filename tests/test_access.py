from __future__ import annotations

import hashlib
from unittest import mock

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import CommandError, call_command
from django.db import connection
from django.db.migrations.executor import MigrationExecutor

from accounts.models import ApiKey, DailyTokenUsage
from documents.ingestion import ingest_document
from documents.models import Collection, Document
from query.models import QueryLog

from .conftest import CONTRACT_DOC, RIGHTS_DOC, word_count

pytestmark = pytest.mark.django_db


@pytest.fixture(autouse=True)
def _require_keys(settings):
    settings.RAG_REQUIRE_API_KEY = True


def auth(key: str) -> dict[str, str]:
    return {"HTTP_AUTHORIZATION": f"Bearer {key}"}


@pytest.fixture
def two_collections(make_document, embedder, settings):
    """Public constitutional rights and private contract notes."""
    settings.CHUNK_MIN_TOKENS = 5
    for text, uri, col in [
        (RIGHTS_DOC, "d:rights", "commentari"),
        (CONTRACT_DOC, "u:contract", "uploads"),
    ]:
        ingest_document(
            make_document(text, uri=uri, collection=col).pk,
            embedder=embedder,
            count_tokens=word_count,
        )


def ask(client, key, **extra):
    return client.post(
        "/api/query/",
        {"question": "risoluzione per inadempimento del contratto", "top_k": 6, **extra},
        content_type="application/json",
        **auth(key),
    )


@pytest.mark.usefixtures("two_collections")
def test_key_without_grants_sees_only_public_collections(client, make_api_key):
    make_api_key("nogrants")
    make_api_key("reader", read=["uploads"])

    # Control: the question does retrieve the private uploads document for a key that may read it.
    granted = ask(client, "reader")
    assert "Contratti" in {c["title"] for c in granted.json()["citations"]}

    response = ask(client, "nogrants")
    assert response.status_code == 200
    assert {c["title"] for c in response.json()["citations"]} <= {"Costituzione"}
    # Nothing from the private document anywhere in the body (citations, answer, snippets).
    for private_text in (b"Contratti", b"recesso", b"risoluzione per inadempimento"):
        assert private_text not in response.content
    log = QueryLog.objects.get(request_id=response.json()["request_id"])
    assert sorted(log.collection_slugs) == ["codici", "commentari"]

    listed = client.get("/api/documents/", **auth("nogrants")).json()["results"]
    assert {d["collection"] for d in listed} == {"commentari"}
    private = Document.objects.get(source_uri="u:contract")
    assert client.get(f"/api/documents/{private.pk}/", **auth("nogrants")).status_code == 404


@pytest.mark.usefixtures("two_collections")
def test_naming_a_forbidden_collection_is_403(client, make_api_key):
    make_api_key("nogrants")
    make_api_key("reader", read=["uploads"])
    for named in (["uploads"], ["commentari", "uploads"]):
        response = ask(client, "nogrants", collections=named)
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "collection_forbidden"
    assert not QueryLog.objects.exists()
    assert ask(client, "nogrants", collections=["commentari"]).status_code == 200
    assert ask(client, "reader", collections=["uploads"]).status_code == 200
    # Unknown and unreadable slugs are indistinguishable, so private slugs can't be probed.
    unknown = ask(client, "nogrants", collections=["nope"])
    assert unknown.status_code == 403
    assert unknown.json()["error"]["code"] == "collection_forbidden"


def test_upload_requires_write_grant(client, make_api_key, settings):
    make_api_key("reader", read=["uploads"])
    make_api_key("writer", write=["uploads"])

    def upload(api_key=None, **extra):
        f = SimpleUploadedFile("a.md", b"# hi\n\ntext")
        headers = auth(api_key) if api_key else {}
        with mock.patch("documents.tasks.ingest_document.delay"):
            return client.post("/api/documents/", {"file": f, **extra}, **headers)

    forbidden = upload("reader")
    assert forbidden.status_code == 403
    assert forbidden.json()["error"]["code"] == "collection_forbidden"
    assert upload("writer", collection="commentari").status_code == 403
    assert upload("writer", collection="nope").json()["error"]["code"] == "collection_forbidden"
    assert not Document.objects.exists()
    assert upload("writer").status_code == 202

    # Anonymous (dev-only) mode writes uploads, like a migrated env key, and nothing else.
    settings.RAG_REQUIRE_API_KEY = False
    assert upload(collection="uploads", key="b").status_code == 202  # `key`: upload identity
    assert upload(collection="commentari").status_code == 403
    assert Document.objects.count() == 2


def test_document_list_is_scoped(client, make_api_key, collections, settings):
    ids = {
        slug: Document.objects.create(source_uri=slug, format="text", collection=c).pk
        for slug, c in collections.items()
    }
    make_api_key("nogrants")
    make_api_key("reader", read=["uploads"])

    def listed(key=None):
        headers = auth(key) if key else {}
        return {d["id"] for d in client.get("/api/documents/", **headers).json()["results"]}

    assert listed("nogrants") == {ids["codici"], ids["commentari"]}
    assert listed("reader") == set(ids.values())
    assert client.get(f"/api/documents/{ids['uploads']}/", **auth("reader")).status_code == 200
    settings.RAG_REQUIRE_API_KEY = False
    assert listed() == set(ids.values())


def test_revoked_key_is_401(client, make_api_key):
    key = make_api_key("revokeme-123")
    assert client.get("/api/documents/", **auth("unknown")).status_code == 401
    assert client.get("/api/documents/").status_code == 401

    assert client.get("/api/documents/", **auth("revokeme-123")).status_code == 200
    key.refresh_from_db()
    first_use = key.last_used_at
    assert first_use is not None
    client.get("/api/documents/", **auth("revokeme-123"))
    key.refresh_from_db()
    assert key.last_used_at == first_use  # written at most once a minute

    call_command("apikey", "revoke", "revokeme")
    assert client.get("/api/documents/", **auth("revokeme-123")).status_code == 401


def test_apikey_command(client, collections, capsys):
    call_command("apikey", "create", "--name", "ci", "--read", "uploads", "--write", "uploads")
    plaintext = capsys.readouterr().out.strip().splitlines()[-1]
    key = ApiKey.objects.get(name="ci")
    assert key.key_hash == hashlib.sha256(plaintext.encode()).hexdigest()
    assert key.prefix == plaintext[:8] and key.daily_token_budget is None
    assert [c.slug for c in key.read_collections.all()] == ["uploads"]
    assert client.get("/api/documents/", **auth(plaintext)).status_code == 200

    call_command("apikey", "create", "--name", "b", "--budget", "2000000")
    assert ApiKey.objects.get(name="b").daily_token_budget == 2_000_000
    with pytest.raises(CommandError, match="nope"):
        call_command("apikey", "create", "--name", "x", "--read", "nope")
    assert not ApiKey.objects.filter(name="x").exists()

    call_command("apikey", "list")
    out = capsys.readouterr().out
    assert "ci" in out and key.prefix in out
    assert plaintext not in out and key.key_hash not in out

    ApiKey.objects.create(name="twin", prefix=key.prefix, key_hash="0" * 64)
    with pytest.raises(CommandError, match="twin"):
        call_command("apikey", "revoke", key.prefix)
    with pytest.raises(CommandError):
        call_command("apikey", "revoke", "zzzzzzzz")
    for too_short in ("", key.prefix[:3]):
        with pytest.raises(CommandError, match="at least 4"):
            call_command("apikey", "revoke", too_short)
    assert ApiKey.objects.filter(is_active=True, name__in=["ci", "b", "twin"]).count() == 3


@pytest.mark.django_db(transaction=True, serialized_rollback=True)
def test_env_keys_are_migrated(monkeypatch, caplog):
    executor = MigrationExecutor(connection)
    executor.migrate([("accounts", "0001_initial")])
    # The test DB was migrated with the developer's own RAG_API_KEYS (settings load .env).
    ApiKey.objects.all().delete()
    long_key = "key-one-" + "x" * 32
    monkeypatch.setenv("RAG_API_KEYS", f" {long_key} , shortkey,")

    executor = MigrationExecutor(connection)
    executor.migrate(executor.loader.graph.leaf_nodes())
    one = ApiKey.objects.get(key_hash=hashlib.sha256(long_key.encode()).hexdigest())
    short = ApiKey.objects.get(key_hash=hashlib.sha256(b"shortkey").hexdigest())
    assert (one.name, one.prefix) == ("env-1", "key-one-")
    # A short legacy key must not be shown in full by `apikey list`: prefix is len // 4.
    assert (short.name, short.prefix) == ("env-2", "sh")
    assert "env-2" in caplog.text and "shorter than 32" in caplog.text
    assert long_key not in caplog.text and "shortkey" not in caplog.text
    assert {c.slug for c in one.read_collections.all()} == set(
        Collection.objects.values_list("slug", flat=True)
    )
    assert [c.slug for c in one.write_collections.all()] == ["uploads"]

    # Idempotent on key_hash: re-running the data migration adds nothing.
    executor = MigrationExecutor(connection)
    executor.migrate([("accounts", "0001_initial")])
    executor = MigrationExecutor(connection)
    executor.migrate(executor.loader.graph.leaf_nodes())
    assert ApiKey.objects.count() == 2


def test_delete_needs_write_grant(client, make_api_key, make_document):
    make_api_key("reader", read=["uploads"])
    make_api_key("writer", read=["uploads"], write=["uploads"])
    make_api_key("stranger")
    document = make_document("# hi\n\ntext")  # uploads
    url = f"/api/documents/{document.pk}/"

    assert client.delete(url, **auth("stranger")).status_code == 404  # unreadable: no leak
    forbidden = client.delete(url, **auth("reader"))
    assert forbidden.status_code == 403
    assert forbidden.json()["error"]["code"] == "collection_forbidden"
    public = make_document("# hi\n\ntext", uri="d:pub", collection="commentari")
    assert client.delete(f"/api/documents/{public.pk}/", **auth("writer")).status_code == 403
    assert Document.objects.count() == 2

    assert client.delete(url, **auth("writer")).status_code == 204
    assert not Document.objects.filter(pk=document.pk).exists()


def test_daily_token_budget_is_enforced(client, make_api_key):
    from datetime import timedelta

    from django.utils import timezone

    capped = make_api_key("capped")
    capped.daily_token_budget = 100_000
    capped.save()
    make_api_key("free")  # budget None = unlimited

    def log(key, tokens, request_id, age=timedelta()):
        row = QueryLog.objects.create(
            request_id=request_id,
            key_id=key.key_hash[:12],
            question="q",
            answer="a",
            found=True,
            grounded=True,
            truncated=False,
            input_tokens=tokens,
            output_tokens=0,
            latency_ms=1,
        )
        QueryLog.objects.filter(pk=row.pk).update(created_at=timezone.now() - age)
        usage, _ = DailyTokenUsage.objects.get_or_create(
            key_hash=key.key_hash, day=(timezone.now() - age).date()
        )
        usage.used_tokens += tokens
        usage.save()

    log(capped, 90, "old", age=timedelta(days=2))  # yesterday's usage doesn't count
    log(capped, 60, "r1")
    assert ask(client, "capped").status_code == 200  # below the reservation-inclusive budget
    # The answer itself is logged too; bring today's total to the budget.
    log(capped, 100_000, "r2")
    blocked = ask(client, "capped")
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "quota_exceeded"
    assert "request_id" in blocked.json()
    assert ask(client, "free").status_code == 200


def test_apikey_create_never_starts_with_a_dash(monkeypatch, capsys, collections):
    tokens = iter(["-leading-dash-token", "good-token-after-retry"])
    monkeypatch.setattr("secrets.token_urlsafe", lambda _n: next(tokens))
    call_command("apikey", "create", "--name", "dash")
    assert capsys.readouterr().out.strip() == "good-token-after-retry"
    assert ApiKey.objects.get(name="dash").prefix == "good-tok"
