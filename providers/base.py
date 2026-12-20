"""Provider-neutral interfaces for chat completion and embeddings.

The rest of the codebase only depends on these protocols, so swapping OpenAI for Anthropic
or a local Ollama model is a configuration change, and tests run against a fake.
"""

from __future__ import annotations

import math
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable


class ProviderError(Exception):
    """Base class for model-provider failures."""


class TransientProviderError(ProviderError):
    """Worth retrying: timeouts, rate limits, 5xx, connection resets."""


class PermanentProviderError(ProviderError):
    """Retrying won't help: bad credentials, invalid request, unknown model."""


class ProviderConfigError(ProviderError):
    """The configured provider/model combination is invalid."""


@dataclass(frozen=True, slots=True)
class Message:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    truncated: bool = False  # the model hit max_tokens; the text is cut off


@runtime_checkable
class ChatProvider(Protocol):
    name: str
    model: str

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None = None,
    ) -> Completion: ...

    def stream(
        self,
        *,
        system: str,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None = None,
    ) -> Generator[str | Completion]:
        """Text deltas, then exactly one final Completion (the full text, usage, truncation).

        Closing the iterator early must close the underlying HTTP response.
        """
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    name: str
    model: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages for storage."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query. Some models (e.g. nomic) use a different prefix than documents."""
        ...


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


def check_dimensions(
    vectors: list[list[float]], expected: int, model: str, *, expected_count: int | None = None
) -> list[list[float]]:
    """Validate the complete successful embedding response before it reaches pgvector."""
    if not isinstance(vectors, list):
        raise TransientProviderError(f"Embedding model {model!r} returned a malformed response")
    if expected_count is not None and len(vectors) != expected_count:
        raise TransientProviderError(
            f"Embedding model {model!r} returned {len(vectors)} vectors for {expected_count} inputs"
        )
    checked: list[list[float]] = []
    for vector in vectors:
        if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes)):
            raise TransientProviderError(f"Embedding model {model!r} returned a malformed vector")
        if len(vector) != expected:
            raise ProviderConfigError(
                f"Embedding model {model!r} returned {len(vector)} dimensions, "
                f"expected {expected}. The pgvector column is fixed-width; "
                "pick a model that supports this size."
            )
        if any(not _finite_number(value) for value in vector):
            raise TransientProviderError(
                f"Embedding model {model!r} returned a non-numeric or non-finite vector"
            )
        checked.append([float(value) for value in vector])
    return checked
