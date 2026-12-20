"""Cross-encoder reranking over Hugging Face text-embeddings-inference (TEI)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import httpx

from .base import PermanentProviderError, TransientProviderError


@runtime_checkable
class RerankProvider(Protocol):
    name: str
    model: str

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        """Relevance of each text to the query in [0, 1], aligned with `texts`."""
        ...


class TeiReranker:
    name = "tei"
    model = "BAAI/bge-reranker-v2-m3"

    def __init__(self, base_url: str, timeout: float) -> None:
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        try:
            response = self._http.post(
                "/rerank", json={"query": query, "texts": texts, "raw_scores": False}
            )
        except httpx.TransportError as exc:
            raise TransientProviderError(f"tei: {exc!r}") from exc
        if response.status_code >= 500 or response.status_code == 429:
            raise TransientProviderError(f"tei {response.status_code}: {response.text[:200]}")
        if response.status_code >= 400:
            raise PermanentProviderError(f"tei {response.status_code}: {response.text[:200]}")
        try:  # TEI returns results in score order, not input order.
            by_index = {int(item["index"]): float(item["score"]) for item in response.json()}
            return [by_index[i] for i in range(len(texts))]
        except (ValueError, KeyError, TypeError) as exc:
            raise TransientProviderError(f"tei: malformed response: {exc!r}") from exc
