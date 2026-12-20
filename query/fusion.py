"""Reciprocal rank fusion: merge the retrieval legs by rank, not by their incomparable scores."""

from __future__ import annotations

from dataclasses import replace

from .retrieval import RetrievedChunk


def fuse(
    rankings: list[list[RetrievedChunk]],
    *,
    k: int = 60,
    limit: int,
    weights: list[float] | None = None,
) -> list[RetrievedChunk]:
    """Score = sum over rankings of w / (k + rank), ranks from 1 (w defaults to 1.0 per ranking);
    de-duplicated by chunk_id.

    `score` keeps the chunk's best vector cosine: legs other than the vector one must pass
    score=0.0, so a chunk only they found has no cosine. Ties keep first-seen order.
    """
    fused: dict[int, float] = {}
    best: dict[int, RetrievedChunk] = {}
    for ranking, weight in zip(rankings, weights or [1.0] * len(rankings), strict=True):
        for rank, chunk in enumerate(ranking, start=1):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + weight / (k + rank)
            if chunk.chunk_id not in best or chunk.score > best[chunk.chunk_id].score:
                best[chunk.chunk_id] = chunk
    order = sorted(fused, key=lambda cid: -fused[cid])[:limit]
    return [replace(best[cid], fused_score=fused[cid]) for cid in order]
