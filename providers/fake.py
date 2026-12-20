"""Deterministic, offline providers for tests and CI.

FakeEmbeddings uses the hashing trick over word unigrams and bigrams, so texts that share
vocabulary land close together. That's crude, but it makes retrieval tests meaningful
without network access or model downloads.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Generator
from itertools import pairwise

from .base import Completion, Message

_WORD = re.compile(r"[a-z0-9_]+")
_DOC_ID = re.compile(r'<document id="(\d+)"')


def _bucket(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % dim, (1.0 if (value >> 63) & 1 else -1.0)


class FakeEmbeddings:
    name = "fake"
    model = "hashing-v1"

    def __init__(self, *, dim: int) -> None:
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        words = _WORD.findall(text.lower())
        features = words + [f"{a} {b}" for a, b in pairwise(words)]
        vector = [0.0] * self.dim
        for feature in features:
            index, sign = _bucket(feature, self.dim)
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeChat:
    """Answers by citing the first document in the prompt, or a scripted reply."""

    name = "fake"
    model = "fake-chat"

    def __init__(self, reply: Callable[[str, list[Message]], str] | None = None) -> None:
        self._reply = reply
        self.calls: list[tuple[str, list[Message]]] = []

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None = None,
    ) -> Completion:
        return self._completion(system, messages)

    def _completion(self, system: str, messages: list[Message]) -> Completion:
        self.calls.append((system, messages))
        prompt = messages[-1].content
        if self._reply is not None:
            text = self._reply(system, messages)
        else:
            ids = _DOC_ID.findall(prompt)
            text = f"Here is what the documentation says [{ids[0]}]." if ids else "NOT_FOUND"
        return Completion(
            text=text,
            input_tokens=len(system.split()) + len(prompt.split()),
            output_tokens=len(text.split()),
            model=self.model,
        )

    def stream(
        self,
        *,
        system: str,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None = None,
    ) -> Generator[str | Completion]:
        """complete()'s text one word at a time, then its Completion."""
        # Both public methods acquire provider slots; don't re-enter complete() here.
        completion = self._completion(system, messages)
        yield from filter(None, re.split(r"(?<= )", completion.text))
        yield completion


class FakeReranker:
    """Scores each text by the share of the query's words it contains."""

    name = "fake"
    model = "word-overlap"

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        words = set(_WORD.findall(query.lower()))
        return [
            len(words & set(_WORD.findall(t.lower()))) / len(words) if words else 0.0 for t in texts
        ]
