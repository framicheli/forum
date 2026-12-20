from __future__ import annotations

from unittest import mock

import pytest

import providers
from config import health
from providers.base import Completion, TransientProviderError
from providers.fake import FakeChat

pytestmark = pytest.mark.django_db


def test_healthz_needs_no_dependencies(client):
    with mock.patch(
        "django.db.backends.base.base.BaseDatabaseWrapper.cursor", side_effect=RuntimeError
    ):
        response = client.get("/healthz", HTTP_AUTHORIZATION="Bearer bad")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readyz_ok_with_skipped_providers(client, redis_up):
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "checks": {
            "database": "ok",
            "redis": "ok",
            "llm": "skipped",
            "llm_fallback": "skipped",
            "embeddings": "skipped",
            "rerank": "skipped",
        },
    }


def test_readyz_fails_when_database_is_down(client, redis_up):
    with mock.patch(
        "django.db.backends.base.base.BaseDatabaseWrapper.cursor", side_effect=RuntimeError
    ):
        response = client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["checks"]["database"] == "failed"


def test_readyz_fails_when_redis_is_down(client, redis_up):
    redis_up.ping.side_effect = ConnectionError
    response = client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["checks"]["redis"] == "failed"


def test_readyz_stays_ready_when_llm_is_degraded(client, redis_up):
    down = mock.patch.object(FakeChat, "complete", side_effect=TransientProviderError("down"))
    with down, pytest.raises(TransientProviderError):
        providers.get_chat_provider().complete(system="", messages=[], max_tokens=1)
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["checks"]["llm"] == "degraded"


def test_fallback_success_does_not_mask_degraded_primary(client, redis_up, settings):
    settings.LLM_FALLBACK_PROVIDER, settings.LLM_FALLBACK_MODEL = "fake", "m"
    ok = Completion(text="x", input_tokens=1, output_tokens=1, model="fake-chat")
    with mock.patch.object(FakeChat, "complete", side_effect=[TransientProviderError("down"), ok]):
        providers.get_chat_provider.cache_clear()
        assert providers.get_chat_provider().complete(system="", messages=[], max_tokens=1) is ok
    response = client.get("/readyz")
    assert response.status_code == 200
    checks = response.json()["checks"]
    assert (checks["llm"], checks["llm_fallback"]) == ("degraded", "ok")


def test_provider_success_marks_ok(client, redis_up):
    providers.get_embedding_provider().embed_query("x")
    assert health.provider_status("embeddings") == "ok"


def test_failed_readyz_check_is_logged(client, redis_up, caplog):
    redis_up.ping.side_effect = ConnectionError
    client.get("/readyz")
    assert any("readyz check" in r.getMessage() and r.exc_info for r in caplog.records)


def test_status_cache_write_does_not_break_provider_success():
    with mock.patch("config.health.cache.set", side_effect=ConnectionError("cache down")):
        assert providers.get_embedding_provider().embed_query("x")


def test_status_cache_write_does_not_mask_provider_failure():
    with (
        mock.patch("config.health.cache.set", side_effect=ConnectionError("cache down")),
        mock.patch.object(FakeChat, "complete", side_effect=TransientProviderError("down")),
        pytest.raises(TransientProviderError, match="down"),
    ):
        providers.get_chat_provider().complete(system="", messages=[], max_tokens=1)


def test_readyz_survives_status_cache_failure(client, redis_up):
    with mock.patch("config.health.cache.get", side_effect=ConnectionError("cache down")):
        response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["checks"]["llm"] == "unknown"
