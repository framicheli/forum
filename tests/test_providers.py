"""Adapter tests at the HTTP boundary: request shape and error classification."""

import json
from types import SimpleNamespace
from unittest import mock

import httpx
import openai
import pytest
from django.core.exceptions import ImproperlyConfigured

import providers
from config.security import check_fallback
from providers import (
    Completion,
    FallbackChat,
    Message,
    PermanentProviderError,
    ProviderConfigError,
    TransientProviderError,
)
from providers.anthropic_provider import AnthropicChat
from providers.base import check_dimensions
from providers.ollama_provider import OllamaChat, OllamaEmbeddings
from providers.openai_provider import OpenAIChat, OpenAIEmbeddings


def ollama_with(handler, cls=OllamaEmbeddings, **kwargs):
    provider = cls(base_url="http://ollama", **kwargs)
    provider._client._http = httpx.Client(
        base_url="http://ollama", transport=httpx.MockTransport(handler)
    )
    return provider


def test_ollama_embeddings_use_nomic_task_prefixes():
    # bge-m3 (the default) needs no prefixes; nomic-embed-text does (it needs EMBEDDING_DIM=768).
    model = "nomic-embed-text"
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.extend(body["input"])
        return httpx.Response(200, json={"embeddings": [[0.1] * 4 for _ in body["input"]]})

    provider = ollama_with(handler, dim=4, model=model)
    provider.embed_documents(["a doc"])
    provider.embed_query("a question")
    assert seen == ["search_document: a doc", "search_query: a question"]


def test_ollama_default_embedding_model_is_bge_m3_without_prefixes():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append((body["model"], *body["input"]))
        return httpx.Response(200, json={"embeddings": [[0.1] * 4 for _ in body["input"]]})

    provider = ollama_with(handler, dim=4)
    provider.embed_query("a question")
    assert seen == [("bge-m3", "a question")]


@pytest.mark.parametrize(
    "vectors",
    [
        [[float("nan")] * 4],
        [[float("inf")] * 4],
        [["not-a-number"] * 4],
        [[True] * 4],
        [[10**10000] * 4],
        [None],
    ],
)
def test_malformed_embedding_values_are_provider_errors(vectors):
    with pytest.raises(TransientProviderError):
        check_dimensions(vectors, 4, "test-model", expected_count=1)


def test_embedding_response_must_be_a_vector_list():
    with pytest.raises(TransientProviderError, match="malformed response"):
        check_dimensions(None, 4, "test-model", expected_count=1)  # type: ignore[arg-type]


def test_embedding_count_must_match_input_count():
    with pytest.raises(TransientProviderError, match="1 vectors for 2 inputs"):
        check_dimensions([[0.1] * 4], 4, "test-model", expected_count=2)


def test_ollama_wrong_dimension_is_a_config_error():
    provider = ollama_with(lambda r: httpx.Response(200, json={"embeddings": [[0.1] * 3]}), dim=4)
    with pytest.raises(ProviderConfigError):
        provider.embed_query("q")


@pytest.mark.parametrize(
    ("status", "error"),
    [(503, TransientProviderError), (429, TransientProviderError), (404, PermanentProviderError)],
)
def test_ollama_errors_are_classified(status, error):
    provider = ollama_with(lambda r: httpx.Response(status, text="nope"), dim=4)
    with pytest.raises(error):
        provider.embed_query("q")


def test_ollama_connection_failure_is_transient():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(TransientProviderError):
        ollama_with(handler, cls=OllamaChat, num_ctx=8192).complete(
            system="s", messages=[Message("user", "hi")], max_tokens=10
        )


def test_ollama_chat_reports_usage():
    def handler(request):
        body = json.loads(request.content)
        assert body["messages"][0] == {"role": "system", "content": "sys"}
        assert body["stream"] is False
        return httpx.Response(
            200, json={"message": {"content": "hi"}, "prompt_eval_count": 12, "eval_count": 3}
        )

    completion = ollama_with(handler, cls=OllamaChat, num_ctx=8192).complete(
        system="sys", messages=[Message("user", "hello")], max_tokens=10
    )
    assert (completion.text, completion.input_tokens, completion.output_tokens) == ("hi", 12, 3)


def test_ollama_chat_sends_configured_num_ctx():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "hi"}})

    ollama_with(handler, cls=OllamaChat, num_ctx=4096).complete(
        system="s", messages=[Message("user", "hi")], max_tokens=10
    )
    assert seen["options"]["num_ctx"] == 4096


def test_ollama_chat_flags_truncation():
    def handler(request):
        return httpx.Response(200, json={"message": {"content": "hi"}, "done_reason": "length"})

    completion = ollama_with(handler, cls=OllamaChat, num_ctx=8192).complete(
        system="s", messages=[Message("user", "hi")], max_tokens=1
    )
    assert completion.truncated


def test_openai_chat_flags_truncation():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "cut"},
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    provider = OpenAIChat(api_key="test")
    provider._client = openai.OpenAI(
        api_key="test",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),  # type: ignore[arg-type]
    )
    completion = provider.complete(system="s", messages=[Message("user", "hi")], max_tokens=1)
    assert completion.truncated


def test_anthropic_chat_flags_truncation():
    provider = AnthropicChat(api_key="test")
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="cut")],
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        model="m",
        stop_reason="max_tokens",
    )
    with mock.patch.object(provider._client.messages, "create", return_value=response):
        completion = provider.complete(system="s", messages=[Message("user", "hi")], max_tokens=1)
    assert completion.truncated


def openai_embeddings(handler):
    provider = OpenAIEmbeddings(api_key="test", dim=4)
    provider._client = openai.OpenAI(
        api_key="test",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),  # type: ignore[arg-type]
    )
    return provider


def test_openai_embeddings_request_fixed_dimensions_and_keep_order():
    def handler(request):
        body = json.loads(request.content)
        assert body["dimensions"] == 4
        data = [
            {"object": "embedding", "index": 1, "embedding": [2.0] * 4},
            {"object": "embedding", "index": 0, "embedding": [1.0] * 4},
        ]
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": data,
                "model": body["model"],
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
        )

    vectors = openai_embeddings(handler).embed_documents(["first", "second"])
    assert vectors == [[1.0] * 4, [2.0] * 4]


def test_openai_rejects_duplicate_embedding_indices():
    response = {
        "object": "list",
        "data": [
            {"object": "embedding", "index": 0, "embedding": [1.0] * 4},
            {"object": "embedding", "index": 0, "embedding": [2.0] * 4},
        ],
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 2, "total_tokens": 2},
    }
    provider = openai_embeddings(lambda r: httpx.Response(200, json=response))
    with pytest.raises(TransientProviderError, match="indices"):
        provider.embed_documents(["first", "second"])


@pytest.mark.parametrize(
    ("status", "error"),
    [(429, TransientProviderError), (500, TransientProviderError), (401, PermanentProviderError)],
)
def test_openai_errors_are_classified(status, error):
    provider = openai_embeddings(
        lambda r: httpx.Response(status, json={"error": {"message": "x", "type": "x"}})
    )
    with pytest.raises(error):
        provider.embed_query("q")


def test_ollama_uses_its_own_timeout(settings):
    settings.LLM_PROVIDER = "ollama"
    settings.OLLAMA_TIMEOUT_SECONDS = 180.0
    providers.get_chat_provider.cache_clear()
    try:
        chat = providers.get_chat_provider()
        assert isinstance(chat, OllamaChat)
        assert chat._client._http.timeout.read == 180.0
    finally:
        providers.get_chat_provider.cache_clear()


class ScriptedChat:
    """Chat stub: yields `deltas` then a Completion, or raises `error` after `fail_after` deltas."""

    def __init__(self, name, *, error=None, deltas=("a ", "b"), fail_after=0):
        self.name = name
        self.model = f"{name}-model"
        self.error, self.deltas, self.fail_after = error, deltas, fail_after
        self.calls = 0
        self.closed = False

    def complete(self, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        return Completion(
            text="".join(self.deltas), input_tokens=1, output_tokens=1, model=self.model
        )

    def stream(self, **kwargs):
        self.calls += 1
        try:
            for i, delta in enumerate(self.deltas):
                if self.error and i == self.fail_after:
                    raise self.error
                yield delta
            if self.error and self.fail_after >= len(self.deltas):
                raise self.error
            yield self.complete_result()
        finally:
            self.closed = True

    def complete_result(self):
        return Completion(
            text="".join(self.deltas), input_tokens=1, output_tokens=1, model=self.model
        )


CALL = {"system": "s", "messages": [Message("user", "q")], "max_tokens": 10}


def test_transient_error_uses_fallback():
    primary = ScriptedChat("p", error=TransientProviderError("down"))
    fallback = ScriptedChat("f")
    chat = FallbackChat(primary, fallback)
    assert chat.model == "p-model"
    assert chat.complete(**CALL).model == "f-model"
    assert (primary.calls, fallback.calls) == (1, 1)
    final = list(chat.stream(**CALL))[-1]
    assert isinstance(final, Completion)
    assert final.model == "f-model"


def test_permanent_error_does_not_fall_back():
    primary = ScriptedChat("p", error=PermanentProviderError("bad key"))
    fallback = ScriptedChat("f")
    chat = FallbackChat(primary, fallback)
    with pytest.raises(PermanentProviderError):
        chat.complete(**CALL)
    with pytest.raises(PermanentProviderError):
        list(chat.stream(**CALL))
    assert fallback.calls == 0


def test_stream_falls_back_only_before_first_delta():
    early = ScriptedChat("p", error=TransientProviderError("x"), fail_after=0)
    fallback = ScriptedChat("f")
    assert next(iter(FallbackChat(early, fallback).stream(**CALL))) == "a "
    assert fallback.calls == 1

    late = ScriptedChat("p", error=TransientProviderError("x"), fail_after=1)
    fallback = ScriptedChat("f")
    stream = FallbackChat(late, fallback).stream(**CALL)
    assert next(stream) == "a "
    with pytest.raises(TransientProviderError):
        next(stream)
    assert fallback.calls == 0

    # close() reaches the active underlying stream
    ok, fallback = ScriptedChat("p"), ScriptedChat("f")
    stream = FallbackChat(ok, fallback).stream(**CALL)
    next(stream)
    stream.close()
    assert ok.closed


def test_fallback_setting_pair_must_be_complete_and_builds_wrapper(settings):
    with pytest.raises(ImproperlyConfigured):
        check_fallback(provider="fake", model="")
    check_fallback(provider="", model="")
    settings.LLM_PROVIDER = "fake"
    settings.LLM_FALLBACK_PROVIDER = "fake"
    settings.LLM_FALLBACK_MODEL = "m"
    providers.get_chat_provider.cache_clear()
    try:
        assert isinstance(providers.get_chat_provider(), FallbackChat)
    finally:
        providers.get_chat_provider.cache_clear()


def test_fallback_config_error_raises_before_any_primary_call(settings):
    settings.LLM_PROVIDER = "fake"
    settings.LLM_FALLBACK_PROVIDER, settings.LLM_FALLBACK_MODEL = "nope", "m"
    providers.get_chat_provider.cache_clear()
    try:
        with pytest.raises(ProviderConfigError, match="nope"):
            providers.get_chat_provider()
        settings.LLM_FALLBACK_PROVIDER, settings.LLM_FALLBACK_MODEL = "openai", "m"
        settings.OPENAI_API_KEY = ""
        with pytest.raises(ProviderConfigError, match="OPENAI_API_KEY"):
            providers.get_chat_provider()
    finally:
        providers.get_chat_provider.cache_clear()


def test_failing_fallback_error_propagates():
    chat = FallbackChat(
        ScriptedChat("p", error=TransientProviderError("a")),
        ScriptedChat("f", error=PermanentProviderError("b")),
    )
    with pytest.raises(PermanentProviderError):
        chat.complete(**CALL)
    with pytest.raises(PermanentProviderError):
        list(chat.stream(**CALL))


def test_empty_stream_is_a_provider_error():
    primary = ScriptedChat("p")
    primary.stream = lambda **kwargs: iter(())  # type: ignore[method-assign]
    with pytest.raises(providers.ProviderError, match="without a Completion"):
        list(FallbackChat(primary, ScriptedChat("f")).stream(**CALL))
