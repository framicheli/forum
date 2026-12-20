"""Pool exhaustion / database outage is a structured, retryable 503, never a bare 500 (B7)."""

from __future__ import annotations

import json

import pytest
from django.db import OperationalError

from query import views

pytestmark = pytest.mark.django_db

BODY = {"question": "Quando si risolve un contratto?", "collections": ["commentari"]}


def _post(client, **extra):
    return client.post("/api/query/", {**BODY, **extra}, content_type="application/json")


def test_pool_timeout_returns_503_with_code_and_retry_after(client, collections, monkeypatch):
    def exhausted(*args, **kwargs):
        raise OperationalError("couldn't get a connection after 10.00 sec")

    monkeypatch.setattr(views, "answer_question", exhausted)
    response = _post(client)
    assert response.status_code == 503
    assert response["Retry-After"] == "5"
    body = response.json()
    assert body["error"]["code"] == "database_unavailable"
    assert body["request_id"] == response["X-Request-ID"]


def test_other_exceptions_still_propagate(client, collections, monkeypatch):
    def bug(*args, **kwargs):
        raise ValueError("a real bug")

    monkeypatch.setattr(views, "answer_question", bug)
    client.raise_request_exception = False
    assert _post(client).status_code == 500


def test_database_failure_mid_stream_emits_database_unavailable(client, collections, monkeypatch):
    def events(*args, **kwargs):
        yield "partial "
        raise OperationalError("couldn't get a connection after 10.00 sec")

    monkeypatch.setattr(views, "stream_answer", events)
    response = _post(client, stream=True)
    assert response.status_code == 200
    body = b"".join(response.streaming_content).decode()
    error = json.loads(body.split("event: error\ndata: ")[1].split("\n")[0])
    assert error["code"] == "database_unavailable"


def test_nodes_release_connections_opened_on_executor_threads():
    """Regression (B7 load test): a budgeted streamed query leaked one pooled connection per
    request from the token reservation on LangGraph's executor thread, until every request
    waited for the pool timeout."""
    import threading

    from django.db import connection

    from query.graph import closes_fresh_connection

    seen: dict[str, object] = {}

    @closes_fresh_connection
    def node(state):
        with connection.cursor() as cursor:  # e.g. TokenBudgetTracker.reserve
            cursor.execute("SELECT 1")
        seen["during"] = connection.connection is not None
        return state

    def executor_thread():
        node({})
        seen["after"] = connection.connection

    thread = threading.Thread(target=executor_thread)
    thread.start()
    thread.join()
    assert seen == {"during": True, "after": None}

    # The request thread already holds its connection: the wrapper must not close it.
    with connection.cursor() as cursor:
        cursor.execute("SELECT 1")
    node({})
    assert connection.connection is not None
