"""Ollama chat and embeddings over HTTP."""

from __future__ import annotations

import json
from collections.abc import Generator, Iterator
from typing import Any

import httpx

from .base import (
    Completion,
    Message,
    PermanentProviderError,
    TransientProviderError,
    check_dimensions,
)

DEFAULT_CHAT_MODEL = "llama3.2:3b"
DEFAULT_EMBEDDING_MODEL = "bge-m3"

# nomic-embed-text is trained with task prefixes; without them retrieval quality drops noticeably.
_TASK_PREFIXES = {"nomic-embed-text": ("search_document: ", "search_query: ")}


class _OllamaClient:
    def __init__(self, base_url: str, timeout: float) -> None:
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._http.post(path, json=payload)
        except httpx.TransportError as exc:
            raise TransientProviderError(f"ollama: {exc!r}") from exc
        _check(response)
        data: dict[str, Any] = response.json()
        return data

    def stream(self, path: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """The NDJSON objects of a streamed response; closing the iterator closes the response."""
        try:
            with self._http.stream("POST", path, json=payload) as response:
                if response.status_code >= 400:
                    response.read()
                _check(response)
                for line in response.iter_lines():
                    if not line:
                        continue
                    try:
                        data: dict[str, Any] = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise TransientProviderError(f"ollama: bad stream line {exc}") from exc
                    if "error" in data:
                        raise TransientProviderError(f"ollama: {data['error']}")
                    yield data
        except httpx.TransportError as exc:
            raise TransientProviderError(f"ollama: {exc!r}") from exc


def _check(response: httpx.Response) -> None:
    if response.status_code >= 500 or response.status_code == 429:
        raise TransientProviderError(f"ollama {response.status_code}: {response.text[:200]}")
    if response.status_code >= 400:
        raise PermanentProviderError(f"ollama {response.status_code}: {response.text[:200]}")


class OllamaChat:
    name = "ollama"

    def __init__(
        self, *, base_url: str, num_ctx: int, model: str = "", timeout: float = 120.0
    ) -> None:
        self._client = _OllamaClient(base_url, timeout)
        self.model = model or DEFAULT_CHAT_MODEL
        self._num_ctx = num_ctx

    def _request(
        self,
        system: str,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None,
        stream: bool,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {"num_predict": max_tokens, "num_ctx": self._num_ctx}
        if temperature is not None:
            options["temperature"] = temperature
        return {
            "model": self.model,
            "stream": stream,
            "options": options,
            "messages": [{"role": "system", "content": system}]
            + [{"role": m.role, "content": m.content} for m in messages],
        }

    def _completion(self, text: str, data: dict[str, Any]) -> Completion:
        return Completion(
            text=text,
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
            model=self.model,
            truncated=data.get("done_reason") == "length",
        )

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None = None,
    ) -> Completion:
        data = self._client.post(
            "/api/chat", self._request(system, messages, max_tokens, temperature, stream=False)
        )
        return self._completion(data.get("message", {}).get("content", ""), data)

    def stream(
        self,
        *,
        system: str,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None = None,
    ) -> Generator[str | Completion]:
        parts: list[str] = []
        final: dict[str, Any] = {}
        payload = self._request(system, messages, max_tokens, temperature, stream=True)
        for data in self._client.stream("/api/chat", payload):
            if text := data.get("message", {}).get("content", ""):
                parts.append(text)
                yield text
            if data.get("done"):
                final = data  # carries the usage counts and done_reason
        yield self._completion("".join(parts), final)


class OllamaEmbeddings:
    name = "ollama"

    def __init__(self, *, base_url: str, model: str = "", dim: int, timeout: float = 120.0) -> None:
        self._client = _OllamaClient(base_url, timeout)
        self.model = model or DEFAULT_EMBEDDING_MODEL
        self.dim = dim
        base_name = self.model.split(":")[0]
        self._doc_prefix, self._query_prefix = _TASK_PREFIXES.get(base_name, ("", ""))

    def _embed(self, texts: list[str]) -> list[list[float]]:
        data = self._client.post("/api/embed", {"model": self.model, "input": texts})
        vectors: list[list[float]] = data.get("embeddings", [])
        return check_dimensions(vectors, self.dim, self.model, expected_count=len(texts))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self._doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._query_prefix + text])[0]
