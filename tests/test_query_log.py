from __future__ import annotations

import hashlib

import pytest
from prometheus_client import REGISTRY

from providers.fake import FakeChat
from query.models import QueryLog
from query.service import answer_question

from .test_query import chunk, graph_with, indexed  # noqa: F401

pytestmark = pytest.mark.django_db


def _answer(embedder, **kw):
    graph = graph_with([chunk(1)], FakeChat(reply=lambda _s, _m: "Use it [1]."), embedder)
    return answer_question("Chi ha pari dignità sociale?", 3, graph=graph, collections=[], **kw)


def test_every_answer_is_logged(embedder):
    result = _answer(embedder, key_id="abc")
    log = QueryLog.objects.get(request_id=result.request_id)
    assert (log.key_id, log.cited_chunk_ids, log.top_score) == ("abc", [1], 0.9)
    assert log.answer == result.answer and log.feedback is None


def test_weak_refusal_still_logs_and_observes_its_top_score(embedder):
    """Refusals are the calibration signal: their best cosine must not vanish."""
    before = REGISTRY.get_sample_value("rag_top_score_count") or 0.0
    below = REGISTRY.get_sample_value("rag_top_score_bucket", {"le": "0.2"}) or 0.0
    graph = graph_with([chunk(1, score=0.2)], FakeChat(), embedder)
    result = answer_question("q?", 3, graph=graph, collections=[])
    assert not result.found
    assert QueryLog.objects.get(request_id=result.request_id).top_score == 0.2
    assert REGISTRY.get_sample_value("rag_top_score_count") == before + 1
    assert REGISTRY.get_sample_value("rag_top_score_bucket", {"le": "0.2"}) == below + 1


def test_log_disabled_writes_nothing(embedder, settings):
    settings.QUERY_LOG_ENABLED = False
    _answer(embedder)
    assert not QueryLog.objects.exists()


def test_log_failure_does_not_fail_the_query(embedder, monkeypatch, caplog):
    def boom(**_kw):
        raise RuntimeError("db down")

    monkeypatch.setattr(QueryLog.objects, "create", boom)
    assert _answer(embedder).answer
    assert "query log write failed" in caplog.text


def test_feedback_is_recorded_once_per_request_and_scoped_to_its_key(
    client, settings, make_api_key
):
    settings.RAG_REQUIRE_API_KEY = True
    make_api_key("k1")
    make_api_key("k2")
    owner = hashlib.sha256(b"k1").hexdigest()[:12]  # QueryLog.key_id predates DB-backed keys
    QueryLog.objects.create(
        request_id="r1", key_id=owner, question="q", answer="a", found=True,
        grounded=True, truncated=False, input_tokens=1, output_tokens=1, latency_ms=1,
    )  # fmt: skip

    def post(rid, key, body):
        return client.post(
            f"/api/query/{rid}/feedback/", body, content_type="application/json",
            headers={"Authorization": f"Bearer {key}"},
        )  # fmt: skip

    assert post("nope", "k1", {"rating": 1}).status_code == 404
    assert post("r1", "k2", {"rating": 1}).status_code == 404
    assert post("r1", "k1", {"rating": 5}).status_code == 400
    assert post("r1", "k1", {"rating": 1, "comment": "x" * 2001}).status_code == 400
    assert post("r1", "k1", {"rating": 1, "comment": "good"}).status_code == 204
    assert post("r1", "k1", {"rating": -1}).status_code == 409
    log = QueryLog.objects.get(request_id="r1")
    assert (log.feedback, log.feedback_comment) == (1, "good")


def test_anonymous_feedback_only_matches_anonymous_log(client):
    QueryLog.objects.create(
        request_id="r2", key_id="abc", question="q", answer="a", found=True,
        grounded=True, truncated=False, input_tokens=1, output_tokens=1, latency_ms=1,
    )  # fmt: skip
    r = client.post("/api/query/r2/feedback/", {"rating": 1}, content_type="application/json")
    assert r.status_code == 404


@pytest.mark.usefixtures("indexed")
def test_reused_request_id_is_logged_under_a_fresh_id_and_feedback_hits_the_right_row(
    client, settings, make_api_key
):
    settings.RAG_REQUIRE_API_KEY = True
    make_api_key("k1", read=["uploads"])
    make_api_key("k2", read=["uploads"])

    def ask(key):
        return client.post(
            "/api/query/", {"question": "Chi ha pari dignità sociale?"},
            content_type="application/json",
            headers={"Authorization": f"Bearer {key}", "X-Request-ID": "fixed-id"},
        )  # fmt: skip

    def rate(rid, key, rating):
        return client.post(
            f"/api/query/{rid}/feedback/", {"rating": rating}, content_type="application/json",
            headers={"Authorization": f"Bearer {key}"},
        ).status_code  # fmt: skip

    first, second, third = ask("k1"), ask("k1"), ask("k2")
    ids = [r.json()["request_id"] for r in (first, second, third)]
    assert ids[0] == "fixed-id" and len(set(ids)) == 3
    assert all(r["X-Request-ID"] == "fixed-id" for r in (first, second, third))
    assert QueryLog.objects.count() == 3
    assert rate(ids[1], "k1", -1) == 204 and rate(ids[2], "k1", 1) == 404
    assert rate(ids[2], "k2", 1) == 204
    assert [QueryLog.objects.get(request_id=i).feedback for i in ids] == [None, -1, 1]
