"""Streaming answers over SSE (F2)."""

from __future__ import annotations

import json
import time
from typing import Any

import anthropic
import httpx
import httpx2
import openai
import pytest
from django.db import connection
from prometheus_client import REGISTRY

from providers import Completion, Message, TransientProviderError, _track
from providers.anthropic_provider import AnthropicChat
from providers.fake import FakeChat
from providers.ollama_provider import OllamaChat
from providers.openai_provider import OpenAIChat
from query.graph import build_query_graph
from query.models import QueryLog
from query.service import QueryResult, stream_answer

from .test_query import (  # noqa: F401
    HISTORY,
    REWRITE,
    chunk,
    condensing_chat,
    graph_with,
    indexed,
    recording_graph,
)

QUESTION = {"question": "Chi ha pari dignità sociale?", "collections": ["uploads"]}


def ask(client, stream: bool, body: dict[str, Any] | None = None):
    return client.post(
        "/api/query/", {**(body or QUESTION), "stream": stream}, content_type="application/json"
    )


def parse_sse(raw: bytes) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in raw.decode().strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def backends() -> int:
    with connection.cursor() as cursor:
        cursor.execute("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()")
        return int(cursor.fetchone()[0])


def backends_settle_at(expected: int) -> int:
    """Postgres drops a closed backend asynchronously: poll briefly instead of racing it."""
    deadline = time.monotonic() + 2
    while (n := backends()) != expected and time.monotonic() < deadline:
        time.sleep(0.02)
    return n


def tokens_out() -> float:
    return (
        REGISTRY.get_sample_value("rag_tokens_total", {"direction": "out", "model": "fake-chat"})
        or 0.0
    )


# Streaming retrieval runs on LangGraph's executor threads, which can't see a test transaction.
stream_db = pytest.mark.django_db(transaction=True, serialized_rollback=True)


@stream_db
@pytest.mark.usefixtures("indexed")
def test_stream_emits_deltas_then_done_matching_non_stream_body(client):
    plain = ask(client, stream=False).json()
    response = ask(client, stream=True)

    assert response.status_code == 200
    assert response["Content-Type"] == "text/event-stream"
    assert response["Cache-Control"] == "no-cache"
    assert response["X-Accel-Buffering"] == "no"
    events = parse_sse(b"".join(response.streaming_content))
    names = [name for name, _ in events]
    assert names[-1] == "done" and set(names[:-1]) == {"delta"} and len(names) > 2
    done = events[-1][1]
    assert done["request_id"] == response["X-Request-ID"]
    assert "".join(e["text"] for _, e in events[:-1]).startswith("Here is what")
    for body in (plain, done):
        body.pop("request_id")
        body["usage"].pop("latency_ms")
        body["usage"]["steps_ms"] = sorted(body["usage"]["steps_ms"])
    assert done == plain
    log = QueryLog.objects.get(request_id=response["X-Request-ID"])
    assert not log.truncated and not log.aborted and log.answer == plain["answer"]


class SlowChat(FakeChat):
    def stream(self, **_):
        for _i in range(1000):
            time.sleep(0.01)
            yield "word "


@pytest.mark.django_db
@pytest.mark.parametrize("streamed", [True, False])
def test_generation_deadline_stops_a_slow_model_as_aborted(embedder, settings, streamed):
    from query.graph import PipelineConfig
    from query.service import answer_question

    graph = build_query_graph(
        chat=SlowChat(),
        embedder=embedder,
        ranker=lambda _q, _v, _k, **_kw: ([chunk(1)], False),
        config=PipelineConfig(
            min_score=0.5,
            min_rerank_score=0.05,
            max_output_tokens=100,
            max_context_tokens=10_000,
            generation_deadline=0.1,
        ),
    )
    start = time.monotonic()
    if streamed:
        result = list(stream_answer("q?", 3, graph=graph, collections=[]))[-1]
        assert isinstance(result, QueryResult)
    else:
        result = answer_question("q?", 3, graph=graph, collections=[])

    assert time.monotonic() - start < 2  # not the 10 s the model would take
    assert result.aborted and not result.truncated  # truncated keeps meaning max_tokens
    assert result.found and result.answer.startswith("word ")
    assert "FOUND" not in result.answer and not result.answer.endswith("[")
    log = QueryLog.objects.get()
    assert log.aborted and not log.truncated
    assert log.input_tokens > 0 and log.output_tokens > 0 and log.model == "fake-chat"


@stream_db
@pytest.mark.usefixtures("indexed")
def test_client_disconnect_still_logs_and_closes(client):
    before, billed = backends(), tokens_out()
    response = ask(client, stream=True)
    content = iter(response.streaming_content)
    assert next(content).startswith(b"event: delta")
    response.close()  # what the WSGI server does when the client goes away

    log = QueryLog.objects.get(request_id=response["X-Request-ID"])
    assert log.aborted and not log.truncated  # truncated keeps meaning "hit max_tokens"
    assert log.question == QUESTION["question"]
    # The model billed for its text: the quota and cost must see it.
    assert log.input_tokens > 0 and log.output_tokens > 0 and log.model == "fake-chat"
    assert tokens_out() > billed
    assert backends_settle_at(before) == before  # the executor thread's connection was closed


@pytest.mark.django_db
def test_disconnect_stops_reading_the_model(embedder):
    read: list[int] = []
    closed = []

    class EndlessChat(FakeChat):
        def stream(self, **_):
            try:
                for i in range(1000):
                    read.append(i)
                    time.sleep(0.005)  # a 5 s answer if nobody stops it
                    yield "word "
            finally:
                closed.append(True)

    graph = graph_with([chunk(1)], EndlessChat(), embedder)
    events = stream_answer("q?", 3, graph=graph, collections=[])
    assert next(events) == "word "
    events.close()

    assert closed and len(read) < 1000
    assert QueryLog.objects.get().answer.startswith("word ")


@stream_db
@pytest.mark.usefixtures("indexed")
def test_provider_failure_mid_stream_emits_error_event(client, monkeypatch):
    def broken(self, **_):
        yield "partial "
        raise TransientProviderError("boom")

    monkeypatch.setattr(FakeChat, "stream", broken)
    events = parse_sse(b"".join(ask(client, stream=True).streaming_content))
    assert events[0] == ("delta", {"text": "partial "})
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "model_provider_unavailable"
    log = QueryLog.objects.get()
    assert events[-1][1]["request_id"] == log.request_id
    assert log.aborted and log.answer == "partial " and log.output_tokens > 0


@stream_db
@pytest.mark.usefixtures("indexed")
def test_provider_failure_before_first_delta_still_estimates_input(client, monkeypatch):
    def broken(self, **_):
        raise TransientProviderError("boom")
        yield  # pragma: no cover

    monkeypatch.setattr(FakeChat, "stream", broken)
    events = parse_sse(b"".join(ask(client, stream=True).streaming_content))
    assert events[-1][0] == "error"
    log = QueryLog.objects.get()
    assert log.aborted and log.answer == ""
    assert log.input_tokens > 0 and log.output_tokens == 0
    assert log.model == "fake-chat"


@pytest.mark.django_db
def test_stream_request_failures_stay_json(client):
    response = ask(client, stream=True, body={"question": "What?", "collections": ["nope"]})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "collection_forbidden"


# --- providers --------------------------------------------------------------


class Body:
    """A response body that records whether the client closed it."""

    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.closed = False

    def __iter__(self):
        yield from self.chunks

    def close(self) -> None:
        self.closed = True


class HttpxBody(Body, httpx.SyncByteStream):
    pass


class Httpx2Body(Body, httpx2.SyncByteStream):  # the anthropic SDK is built on httpx2
    pass


def sse(*events: tuple[str | None, dict[str, Any] | str]) -> list[bytes]:
    out = []
    for name, data in events:
        payload = data if isinstance(data, str) else json.dumps(data)
        out.append(((f"event: {name}\n" if name else "") + f"data: {payload}\n\n").encode())
    return out


def _openai_chunk(**kw):
    return {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m", **kw}


OPENAI = sse(
    (None, _openai_chunk(choices=[{"index": 0, "delta": {"content": "Hel"}}])),
    (None, _openai_chunk(choices=[{"index": 0, "delta": {"content": "lo"}}])),
    (None, _openai_chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "length"}])),
    (None, _openai_chunk(choices=[], usage={"prompt_tokens": 5, "completion_tokens": 2,
                                            "total_tokens": 7})),
    (None, "[DONE]"),
)  # fmt: skip

ANTHROPIC = sse(
    ("message_start", {"type": "message_start", "message": {
        "id": "msg", "type": "message", "role": "assistant", "model": "m", "content": [],
        "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 1}}}),
    ("content_block_start", {"type": "content_block_start", "index": 0,
                             "content_block": {"type": "text", "text": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "text_delta", "text": "Hel"}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "text_delta", "text": "lo"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("message_delta", {"type": "message_delta",
                       "delta": {"stop_reason": "max_tokens", "stop_sequence": None},
                       "usage": {"output_tokens": 2}}),
    ("message_stop", {"type": "message_stop"}),
)  # fmt: skip

OLLAMA = [
    json.dumps(line).encode() + b"\n"
    for line in (
        {"model": "m", "message": {"role": "assistant", "content": "Hel"}, "done": False},
        {"model": "m", "message": {"role": "assistant", "content": "lo"}, "done": False},
        {"model": "m", "message": {"content": ""}, "done": True, "done_reason": "length",
         "prompt_eval_count": 5, "eval_count": 2},
    )
]  # fmt: skip


def _provider(kind: str, chunks: list[bytes], requests: list[Any]) -> tuple[Any, Body]:
    lib = httpx2 if kind == "anthropic" else httpx
    body = (Httpx2Body if kind == "anthropic" else HttpxBody)(chunks)

    def handler(request):
        requests.append(request)
        return lib.Response(200, stream=body)

    transport = lib.MockTransport(handler)
    provider: Any
    if kind == "openai":
        provider = OpenAIChat(api_key="test")
        provider._client = openai.OpenAI(
            api_key="test",
            max_retries=0,
            http_client=httpx.Client(transport=transport),  # type: ignore[arg-type]
        )
    elif kind == "anthropic":
        provider = AnthropicChat(api_key="test")
        provider._client = anthropic.Anthropic(
            api_key="test", max_retries=0, http_client=httpx2.Client(transport=transport)
        )
    else:
        provider = OllamaChat(base_url="http://ollama", num_ctx=8192)
        provider._client._http = httpx.Client(base_url="http://ollama", transport=transport)
    return provider, body


PROVIDERS = {"openai": OPENAI, "anthropic": ANTHROPIC, "ollama": OLLAMA}


def _stream(provider):
    return provider.stream(system="s", messages=[Message("user", "hi")], max_tokens=2)


@pytest.mark.parametrize("kind", PROVIDERS)
def test_each_provider_stream_yields_final_completion(kind):
    requests: list[Any] = []
    provider, _ = _provider(kind, PROVIDERS[kind], requests)
    items = list(_stream(provider))

    assert items[:-1] == ["Hel", "lo"]
    final = items[-1]
    assert isinstance(final, Completion)
    assert (final.text, final.input_tokens, final.output_tokens) == ("Hello", 5, 2)
    assert final.truncated  # A11: max_tokens still reaches usage.truncated
    sent = json.loads(requests[0].content)
    assert sent["stream"] is True
    if kind == "openai":
        assert sent["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("kind", PROVIDERS)
def test_closing_a_provider_stream_closes_the_response(kind):
    provider, body = _provider(kind, PROVIDERS[kind], [])
    stream = _stream(provider)
    assert next(stream) == "Hel"
    stream.close()
    assert body.closed


@pytest.mark.django_db  # mark_provider
def test_stream_errors_mid_iteration_are_tracked():
    class Chat:
        name = "fake"

        def stream(self):
            yield "a"
            raise TransientProviderError("x")

    from prometheus_client import REGISTRY

    labels = {"provider": "fake", "kind": "transient"}
    before = REGISTRY.get_sample_value("rag_provider_errors_total", labels) or 0.0
    stream = _track(Chat(), "llm", "stream").stream()
    assert next(stream) == "a"
    with pytest.raises(TransientProviderError):
        next(stream)
    assert REGISTRY.get_sample_value("rag_provider_errors_total", labels) == before + 1


def test_anthropic_error_event_mid_stream_is_transient():
    chunks = ANTHROPIC[:3] + sse(
        ("error", {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
    )
    provider, _ = _provider("anthropic", chunks, [])
    stream = _stream(provider)
    assert next(stream) == "Hel"
    with pytest.raises(TransientProviderError):
        next(stream)


def test_ollama_garbled_stream_line_is_transient():
    provider, _ = _provider("ollama", [OLLAMA[0], b'{"model": "m", "mess\n'], [])
    stream = _stream(provider)
    assert next(stream) == "Hel"
    with pytest.raises(TransientProviderError):
        next(stream)


@pytest.mark.django_db
def test_streaming_with_history_condenses_first(embedder):
    graph, seen = recording_graph(condensing_chat(), embedder)
    items = list(stream_answer("e poi?", 5, graph=graph, history=HISTORY, collections=[]))
    assert seen == [REWRITE]
    final = items[-1]
    assert isinstance(final, QueryResult)
    assert final.found and "condense" in final.timings_ms
    assert QueryLog.objects.get().search_query == REWRITE


@pytest.mark.django_db
def test_deadline_partial_answer_is_coherent_and_flagged_in_the_body(embedder):
    from query.graph import PipelineConfig
    from query.service import answer_question
    from query.views import _body

    class CitingChat(FakeChat):
        def stream(self, **_):
            for word in ["Caching", "works", "[1]", "and"]:
                yield word + " "
            time.sleep(0.15)  # past the deadline: the next delta is the last one read
            yield "[2"
            yield "never read"

    graph = build_query_graph(
        chat=CitingChat(),
        embedder=embedder,
        ranker=lambda _q, _v, _k, **_kw: ([chunk(7)], False),
        config=PipelineConfig(
            min_score=0.5,
            min_rerank_score=0.05,
            max_output_tokens=100,
            max_context_tokens=10_000,
            generation_deadline=0.1,
        ),
    )
    body = _body(answer_question("q?", 3, graph=graph, collections=[]))

    assert body["usage"]["aborted"] is True and body["usage"]["truncated"] is False
    assert body["found"] and body["answer"].startswith("Caching works [7]")  # relabelled
    assert [c["chunk_id"] for c in body["citations"]] == [7]
    assert body["answer"] == "Caching works [7] and"  # the cut-off marker is stripped


@pytest.mark.django_db
def test_aborted_stream_is_billed_to_the_model_that_served_it(embedder):
    from providers import FallbackChat

    class Down(FakeChat):
        model = "primary-model"

        def stream(self, **_):
            raise TransientProviderError("down")
            yield  # pragma: no cover

    class Endless(FakeChat):
        model = "fallback-model"

        def stream(self, **_):
            for _i in range(1000):
                yield "word "

    graph = graph_with([chunk(1)], FallbackChat(Down(), Endless()), embedder)
    events = stream_answer("q?", 3, graph=graph, collections=[])
    assert next(events) == "word "
    events.close()  # the client left

    log = QueryLog.objects.get()
    assert log.aborted and log.model == "fallback-model"
