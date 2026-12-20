"""Build the configured chat and embedding providers from Django settings."""

from __future__ import annotations

import inspect
import logging
import threading
from collections.abc import Callable, Generator, Iterator
from contextlib import closing, contextmanager
from functools import cache, wraps
from typing import Any

from django.conf import settings

from config.health import mark_provider
from config.metrics import (
    PROVIDER_CALLS,
    PROVIDER_ERRORS,
    PROVIDER_FALLBACKS,
    PROVIDER_OVERLOADS,
)

from .base import (
    ChatProvider,
    Completion,
    EmbeddingProvider,
    Message,
    PermanentProviderError,
    ProviderConfigError,
    ProviderError,
    TransientProviderError,
)
from .control import (
    CircuitOpen,
    ProviderOverloaded,
    circuit_before,
    circuit_failure,
    circuit_success,
    provider_lease,
)
from .rerank import RerankProvider

__all__ = [
    "ChatProvider",
    "CircuitOpen",
    "Completion",
    "EmbeddingProvider",
    "FallbackChat",
    "Message",
    "PermanentProviderError",
    "ProviderConfigError",
    "ProviderError",
    "ProviderOverloaded",
    "RerankProvider",
    "TransientProviderError",
    "get_chat_provider",
    "get_embedding_provider",
    "get_rerank_provider",
]


logger = logging.getLogger(__name__)


def _require(value: str, name: str) -> str:
    if not value:
        raise ProviderConfigError(f"{name} must be set for the selected provider")
    return value


@contextmanager
def _health(obj: object, kind: str) -> Iterator[None]:
    lease = None
    try:
        circuit_before(obj, kind)
        lease = provider_lease(obj, kind)
        yield
    except CircuitOpen:
        mark_provider(kind, False)
        PROVIDER_ERRORS.labels(getattr(obj, "name", kind), "transient").inc()
        raise
    except ProviderOverloaded:
        PROVIDER_OVERLOADS.labels(getattr(obj, "name", kind)).inc()
        raise
    except ProviderError as exc:
        if not isinstance(exc, ProviderConfigError):
            if isinstance(exc, TransientProviderError):
                circuit_failure(obj, kind)
            mark_provider(kind, False)
            PROVIDER_ERRORS.labels(
                getattr(obj, "name", kind),
                "transient" if isinstance(exc, TransientProviderError) else "permanent",
            ).inc()
        raise
    else:
        circuit_success(obj, kind)
        mark_provider(kind, True)
    finally:
        if lease is not None:
            lease.release()


def _tracked_stream[T](stream: Iterator[T], obj: object, kind: str) -> Generator[T]:
    with _health(obj, kind):
        yield from stream  # close() reaches the provider's generator too


def _track[T](obj: T, kind: str, *methods: str) -> T:
    """Record the last-known provider health on `obj`'s methods; type and attributes stay intact.

    Generator methods (chat.stream) are tracked while they are iterated, not when created.
    """
    for name in methods:
        original = getattr(obj, name)

        @wraps(original)
        def tracked(*args: Any, _original: Callable[..., Any] = original, **kwargs: Any) -> Any:
            PROVIDER_CALLS.labels(getattr(obj, "name", kind)).inc()
            if inspect.isgeneratorfunction(_original):
                return _tracked_stream(_original(*args, **kwargs), obj, kind)
            with _health(obj, kind):
                return _original(*args, **kwargs)

        setattr(obj, name, tracked)
    return obj


class FallbackChat:
    """Primary chat model; on a transient error, ask the fallback once.

    Streams fall back only before the first delta: after that the primary's error propagates.
    name/model are the primary's; each Completion carries the model that really answered.
    """

    def __init__(self, primary: ChatProvider, fallback: ChatProvider) -> None:
        self.primary, self.fallback = primary, fallback
        self.name, self.model = primary.name, primary.model
        self._local = threading.local()

    @property
    def served_model(self) -> str:
        """The model behind this thread's latest stream (set before its first delta)."""
        return str(getattr(self._local, "model", self.model))

    def _fell_back(self, exc: TransientProviderError) -> None:
        PROVIDER_FALLBACKS.labels(self.primary.name, self.fallback.name).inc()
        logger.warning(
            "chat fallback %s -> %s after transient error: %s",
            self.primary.name,
            self.fallback.name,
            exc,
        )

    def complete(self, **kwargs: Any) -> Completion:
        try:
            return self.primary.complete(**kwargs)
        except ProviderOverloaded:
            raise  # local admission pressure must not create a fallback stampede
        except TransientProviderError as exc:
            self._fell_back(exc)
            return self.fallback.complete(**kwargs)

    @staticmethod
    def _first(stream: Generator[str | Completion]) -> str | Completion:
        try:
            return next(stream)
        except StopIteration:
            raise ProviderError("chat stream ended without a Completion") from None

    def stream(self, **kwargs: Any) -> Generator[str | Completion]:
        active = self.primary.stream(**kwargs)
        self._local.model = self.primary.model
        try:
            first = self._first(active)
        except ProviderOverloaded:
            active.close()
            raise  # local admission pressure must not create a fallback stampede
        except TransientProviderError as exc:
            self._fell_back(exc)
            active = self.fallback.stream(**kwargs)
            self._local.model = self.fallback.model
            first = self._first(active)
        with closing(active):  # close() reaches whichever stream is live
            yield first
            yield from active


@cache
def get_chat_provider() -> ChatProvider:
    primary = _track(
        _build_chat(settings.LLM_PROVIDER, settings.LLM_MODEL), "llm", "complete", "stream"
    )
    if not settings.LLM_FALLBACK_PROVIDER:
        return primary
    fallback = _track(
        _build_chat(settings.LLM_FALLBACK_PROVIDER, settings.LLM_FALLBACK_MODEL),
        "llm_fallback",  # own status, or its success would mask the primary's "degraded"
        "complete",
        "stream",
    )
    return FallbackChat(primary, fallback)


@cache
def get_embedding_provider() -> EmbeddingProvider:
    return _track(_build_embeddings(), "embeddings", "embed_documents", "embed_query")


@cache
def get_rerank_provider() -> RerankProvider | None:
    """None when reranking is off (RERANK_PROVIDER=none): retrieval keeps the fused order."""
    kind = settings.RERANK_PROVIDER
    if kind == "none":
        return None
    reranker: RerankProvider
    if kind == "tei":
        from .rerank import TeiReranker

        reranker = TeiReranker(
            _require(settings.RERANK_URL, "RERANK_URL"), settings.RERANK_TIMEOUT_SECONDS
        )
    elif kind == "fake":
        from .fake import FakeReranker

        reranker = FakeReranker()
    else:
        raise ProviderConfigError(f"Unknown RERANK_PROVIDER {kind!r}")
    return _track(reranker, "rerank", "rerank")


def _build_chat(kind: str, model: str) -> ChatProvider:
    timeout = settings.PROVIDER_TIMEOUT_SECONDS
    if kind == "openai":
        from .openai_provider import OpenAIChat

        return OpenAIChat(
            api_key=_require(settings.OPENAI_API_KEY, "OPENAI_API_KEY"),
            model=model,
            timeout=timeout,
        )
    if kind == "anthropic":
        from .anthropic_provider import AnthropicChat

        return AnthropicChat(
            api_key=_require(settings.ANTHROPIC_API_KEY, "ANTHROPIC_API_KEY"),
            model=model,
            timeout=timeout,
        )
    if kind == "ollama":
        from .ollama_provider import OllamaChat

        return OllamaChat(
            base_url=settings.OLLAMA_BASE_URL,
            num_ctx=settings.OLLAMA_NUM_CTX,
            model=model,
            timeout=settings.OLLAMA_TIMEOUT_SECONDS,
        )
    if kind == "fake":
        from .fake import FakeChat

        return FakeChat()
    raise ProviderConfigError(f"Unknown chat provider {kind!r}")


def _build_embeddings() -> EmbeddingProvider:
    kind = settings.EMBEDDING_PROVIDER
    model = settings.EMBEDDING_MODEL
    dim = settings.EMBEDDING_DIM
    timeout = settings.PROVIDER_TIMEOUT_SECONDS
    if kind == "openai":
        from .openai_provider import OpenAIEmbeddings

        return OpenAIEmbeddings(
            api_key=_require(settings.OPENAI_API_KEY, "OPENAI_API_KEY"),
            model=model,
            dim=dim,
            timeout=timeout,
        )
    if kind == "ollama":
        from .ollama_provider import OllamaEmbeddings

        return OllamaEmbeddings(
            base_url=settings.OLLAMA_BASE_URL,
            model=model,
            dim=dim,
            timeout=settings.OLLAMA_TIMEOUT_SECONDS,
        )
    if kind == "fake":
        from .fake import FakeEmbeddings

        return FakeEmbeddings(dim=dim)
    if kind == "anthropic":
        raise ProviderConfigError(
            "Anthropic has no embeddings API; set EMBEDDING_PROVIDER to openai or ollama"
        )
    raise ProviderConfigError(f"Unknown EMBEDDING_PROVIDER {kind!r}")
