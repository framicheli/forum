from __future__ import annotations

import threading
import time
from unittest import mock

import pytest
from django.db import close_old_connections
from django.test import Client

from providers import (
    CircuitOpen,
    Completion,
    FallbackChat,
    Message,
    ProviderOverloaded,
    TransientProviderError,
    _track,
)
from providers.control import acquire_slot
from providers.fake import FakeChat
from query.service import answer_question

from .test_query import chunk, graph_with

pytestmark = pytest.mark.django_db


def test_fake_stream_uses_one_provider_slot(settings):
    settings.PROVIDER_MAX_CONCURRENT_LLM = 1
    chat = _track(FakeChat(), "llm", "complete", "stream")
    messages = [Message("user", "test")]
    stream = chat.stream(system="", messages=messages, max_tokens=20)
    assert next(stream) == "NOT_FOUND"
    with pytest.raises(ProviderOverloaded):
        chat.complete(system="", messages=messages, max_tokens=20)
    stream.close()
    assert chat.complete(system="", messages=messages, max_tokens=20).text == "NOT_FOUND"


def test_admission_slot_is_released_and_reusable():
    lease = acquire_slot("test", "one", 1, 60)
    assert lease is not None
    with pytest.raises(ProviderOverloaded):
        acquire_slot("test", "one", 1, 60)
    lease.release()
    lease.release()  # idempotent
    replacement = acquire_slot("test", "one", 1, 60)
    assert replacement is not None
    replacement.release()


def test_shared_cache_outage_keeps_a_local_bound_and_does_not_break_calls():
    with mock.patch("providers.control.cache.add", side_effect=RuntimeError("cache down")):
        lease = acquire_slot("cache-down", "one", 1, 60)
        assert lease is not None and lease.shared_key is None
        with pytest.raises(ProviderOverloaded):
            acquire_slot("cache-down", "one", 1, 60)
        lease.release()


def test_provider_circuit_opens_after_transient_failures_and_recovers(settings):
    settings.PROVIDER_CIRCUIT_FAILURE_THRESHOLD = 2
    settings.PROVIDER_CIRCUIT_COOLDOWN_SECONDS = 60

    class Provider:
        name = "test"
        model = "model"

        def __init__(self):
            self.calls = 0
            self.fail = True

        def complete(self, **kwargs):
            self.calls += 1
            if self.fail:
                raise TransientProviderError("down")
            return Completion("ok", 1, 1, self.model)

    raw = Provider()
    provider = _track(raw, "llm", "complete")
    for _ in range(2):
        with pytest.raises(TransientProviderError):
            provider.complete()
    with pytest.raises(CircuitOpen):
        provider.complete()
    assert raw.calls == 2  # the open circuit rejected the call before the provider

    from django.core.cache import cache

    cache.clear()  # simulate cooldown expiry in the shared cache
    raw.fail = False
    assert provider.complete().text == "ok"


def test_local_provider_pressure_does_not_trigger_fallback(settings):
    settings.PROVIDER_MAX_CONCURRENT_LLM = 1
    started = threading.Event()
    release = threading.Event()

    class Blocking(FakeChat):
        def complete(self, **kwargs):
            started.set()
            assert release.wait(5)
            return Completion("primary", 1, 1, "primary")

    primary = _track(Blocking(), "llm", "complete")
    fallback = FakeChat()
    chat = FallbackChat(primary, fallback)
    errors: list[Exception] = []

    def first_call():
        try:
            chat.complete()
        except Exception as exc:  # pragma: no cover - asserted below
            errors.append(exc)
        finally:
            close_old_connections()

    thread = threading.Thread(target=first_call)
    thread.start()
    assert started.wait(5)
    with pytest.raises(ProviderOverloaded):
        chat.complete()
    assert fallback.calls == []
    release.set()
    thread.join(5)
    assert not thread.is_alive() and errors == []


@pytest.mark.django_db(transaction=True, serialized_rollback=True)
def test_per_key_query_admission_returns_429_while_first_is_running(make_api_key, settings):
    settings.QUERY_MAX_CONCURRENT_GLOBAL = 0
    settings.QUERY_MAX_CONCURRENT_PER_KEY = 1
    key = make_api_key("query-overload", read=["uploads"])
    plaintext = key.name.removeprefix("test-")
    started = threading.Event()
    release = threading.Event()
    first_status: list[int] = []

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return answer_question(*args, **kwargs)

    def first_request():
        try:
            client = Client(HTTP_AUTHORIZATION=f"Bearer {plaintext}")
            response = client.post(
                "/api/query/",
                {"question": "Chi ha pari dignità sociale?"},
                content_type="application/json",
            )
            first_status.append(response.status_code)
        finally:
            close_old_connections()

    with mock.patch("query.views.answer_question", side_effect=slow):
        thread = threading.Thread(target=first_request)
        thread.start()
        assert started.wait(5)
        second = Client(HTTP_AUTHORIZATION=f"Bearer {plaintext}").post(
            "/api/query/",
            {"question": "Chi ha pari dignità sociale?"},
            content_type="application/json",
        )
        assert second.status_code == 429
        assert second.json()["error"]["code"] == "query_overloaded"
        release.set()
        thread.join(5)

    assert not thread.is_alive() and first_status == [200]


@pytest.mark.django_db(transaction=True, serialized_rollback=True)
def test_closing_an_uniterated_stream_releases_admission(client, settings):
    settings.QUERY_MAX_CONCURRENT_PER_KEY = 1
    response = client.post(
        "/api/query/",
        {"question": "Chi ha pari dignità sociale?", "stream": True},
        content_type="application/json",
    )
    assert response.status_code == 200
    response.close()  # deliberately never iterate streaming_content

    following = client.post(
        "/api/query/", {"question": "Chi ha pari dignità sociale?"}, content_type="application/json"
    )
    assert following.status_code == 200


def test_whole_query_deadline_returns_a_structured_503(client, settings):
    settings.RAG_REQUEST_DEADLINE_SECONDS = 0
    response = client.post(
        "/api/query/", {"question": "Chi ha pari dignità sociale?"}, content_type="application/json"
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "request_deadline_exceeded"


def test_whole_query_deadline_bounds_generation(embedder, settings):
    settings.RAG_REQUEST_DEADLINE_SECONDS = 0.2

    class Slow(FakeChat):
        def stream(self, **kwargs):
            yield "partial "
            time.sleep(0.3)
            yield Completion("partial late", 1, 1, "slow")

    result = answer_question(
        "q?", 3, graph=graph_with([chunk(1)], Slow(), embedder), collections=[]
    )
    assert result.aborted
    assert result.answer == "partial"
