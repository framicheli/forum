from __future__ import annotations

from unittest import mock

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from kombu.exceptions import OperationalError
from rest_framework.throttling import ScopedRateThrottle

pytestmark = pytest.mark.django_db


def test_missing_or_wrong_key_is_401(client, settings, make_api_key):
    settings.RAG_REQUIRE_API_KEY = True
    make_api_key("k1")
    assert client.get("/api/documents/").status_code == 401
    assert client.get("/api/documents/", HTTP_AUTHORIZATION="Bearer nope").status_code == 401


def test_valid_key_is_accepted(client, settings, make_api_key):
    settings.RAG_REQUIRE_API_KEY = True
    make_api_key("k1")
    assert client.get("/api/documents/", HTTP_AUTHORIZATION="Bearer k1").status_code == 200


def test_no_configured_keys_fails_closed(client, settings):
    settings.RAG_REQUIRE_API_KEY = True
    assert client.get("/api/documents/", HTTP_AUTHORIZATION="Bearer anything").status_code == 401


def test_wrong_key_is_401_even_in_anonymous_mode(client):
    assert client.get("/api/documents/", HTTP_AUTHORIZATION="Bearer nope").status_code == 401


def test_documents_endpoint_is_rate_limited(client):
    with mock.patch.dict(ScopedRateThrottle.THROTTLE_RATES, {"documents": "2/min"}):
        codes = [client.get("/api/documents/").status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_throttle_cache_outage_does_not_take_the_api_down(
    client, settings, django_capture_on_commit_callbacks
):
    settings.CACHES = {
        "default": {
            "BACKEND": "django.core.cache.backends.redis.RedisCache",
            "LOCATION": "redis://127.0.0.1:1/0",
            "OPTIONS": {"socket_connect_timeout": 1, "socket_timeout": 1},
        }
    }
    with (
        mock.patch("documents.tasks.ingest_document.delay", side_effect=OperationalError("down")),
        django_capture_on_commit_callbacks(execute=True),
    ):
        response = client.post(
            "/api/documents/", {"file": SimpleUploadedFile("n.md", b"# N\n\nhi")}
        )

    assert response.status_code == 202
    assert response.json()["status"] == "queued"
