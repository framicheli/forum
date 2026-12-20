"""Retrieval SQL, written by hand so the query plan is visible and tunable.

The full-text leg lives here too; query/fusion.py merges the legs by reciprocal rank.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from django.conf import settings
from django.db import connection, transaction

from documents.models import LANGUAGES


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: int
    document_id: int
    title: str
    heading_path: str
    text: str
    url: str
    score: float  # cosine similarity in [-1, 1]; higher is closer (0.0: found by text only)
    token_count: int = 0
    source_uri: str = ""
    fused_score: float = 0.0  # reciprocal rank fusion score; orders the fused list
    rerank_score: float | None = None  # cross-encoder relevance in [0, 1]; None: not reranked
    bound_ref: bool = False  # named with its code ("art. 1453 c.c."): exempt from the score gate
    valid_as_of: date | None = None


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{v:.7g}" for v in vector) + "]"


# HNSW filters after the index scan; iterative_scan (pgvector>=0.8) keeps scanning until LIMIT
# rows pass the collection/model filter, so small collections aren't starved.
VECTOR_SEARCH_SQL = """
    SELECT c.id, c.document_id, d.published_title, c.heading_path, c.text, c.source_url,
           1 - (c.embedding <=> %(q)s::vector) AS score, c.token_count,
           d.source_uri, d.published_valid_as_of
    FROM documents_chunk AS c
    JOIN documents_document AS d ON d.id = c.document_id
    WHERE c.embedding_model = %(model)s AND d.collection_id = ANY(%(cids)s)
      AND d.published_generation IS NOT NULL
    ORDER BY c.embedding <=> %(q)s::vector
    LIMIT %(k)s
"""


def vector_search(
    embedding: list[float], top_k: int, *, embedding_model: str, collection_ids: list[int]
) -> list[RetrievedChunk]:
    """Nearest chunks by cosine distance; served by the HNSW index (ORDER BY ... LIMIT)."""
    # HNSW returns at most hnsw.ef_search rows (default 40): raise it for this transaction.
    # strict_order, not relaxed_order, so rows still come back in exact distance order.
    with transaction.atomic(), connection.cursor() as cursor:
        cursor.execute("SET LOCAL statement_timeout = %s", [settings.RAG_RETRIEVAL_TIMEOUT_MS])
        cursor.execute("SET LOCAL hnsw.ef_search = %s", [settings.RAG_HNSW_EF_SEARCH])
        cursor.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        cursor.execute(
            VECTOR_SEARCH_SQL,
            {
                "q": _vector_literal(embedding),
                "k": top_k,
                "model": embedding_model,
                "cids": collection_ids,
            },
        )
        rows = cursor.fetchall()
    return [
        RetrievedChunk(
            chunk_id=row[0],
            document_id=row[1],
            title=row[2],
            heading_path=row[3],
            text=row[4],
            url=row[5],
            score=float(row[6]),
            token_count=row[7],
            source_uri=row[8],
            valid_as_of=row[9],
        )
        for row in rows
    ]


_NEGATION = re.compile(r"(^|[\s(])-+")

# Same embedding_model filter as the vector leg, so both legs rank the same chunk set.
TEXT_SEARCH_SQL = """
    WITH q AS (
        -- OR instead of websearch's AND: natural questions never match every term.
        -- Quoted phrases keep their <-> operator.
        SELECT replace(websearch_to_tsquery(%(lang)s::regconfig, %(q)s)::text, ' & ', ' | ')
               ::tsquery AS query
    )
    SELECT * FROM (
        SELECT c.id, c.document_id, d.published_title, c.heading_path, c.text, c.source_url,
               ts_rank_cd(c.search_vector, q.query) AS score, c.token_count,
               d.source_uri, d.published_valid_as_of
        FROM documents_chunk AS c
        JOIN documents_document AS d ON d.id = c.document_id, q
        WHERE c.embedding_model = %(model)s AND d.collection_id = ANY(%(cids)s)
          AND d.published_generation IS NOT NULL
          AND c.search_vector @@ q.query
    ) AS hits
    -- rank 0 = matched only through a negation: never a real hit, whatever syntax made it
    WHERE score > 0
    ORDER BY score DESC, id
    LIMIT %(k)s
"""


def text_search(
    question: str,
    top_k: int,
    *,
    collection_ids: list[int],
    language: str,
    embedding_model: str,
) -> list[RetrievedChunk]:
    """Full-text matches (GIN index). `score` is ts_rank_cd: use it for ordering only.

    A question of only stopwords yields an empty tsquery, which matches nothing.
    """
    if language not in LANGUAGES:
        raise ValueError(f"unsupported language {language!r}")
    # Under OR a websearch negation ("-x" -> "!x") would match nearly every chunk.
    question = _NEGATION.sub(r"\1", question)
    with transaction.atomic(), connection.cursor() as cursor:
        cursor.execute("SET LOCAL statement_timeout = %s", [settings.RAG_RETRIEVAL_TIMEOUT_MS])
        cursor.execute(
            TEXT_SEARCH_SQL,
            {
                "lang": language,
                "q": question,
                "k": top_k,
                "model": embedding_model,
                "cids": collection_ids,
            },
        )
        rows = cursor.fetchall()
    return [
        RetrievedChunk(
            chunk_id=row[0],
            document_id=row[1],
            title=row[2],
            heading_path=row[3],
            text=row[4],
            url=row[5],
            score=float(row[6]),
            token_count=row[7],
            source_uri=row[8],
            valid_as_of=row[9],
        )
        for row in rows
    ]


ARTICLE_LIMIT = 10

# Exact article number (and code, when the question named one) in the current embedding model;
# `score` is the real cosine to the query, so the refusal gate still sees a meaningful number.
ARTICLE_SQL = """
    SELECT c.id, c.document_id, d.published_title, c.heading_path, c.text, c.source_url,
           1 - (c.embedding <=> %(q)s::vector) AS score, c.token_count,
               d.source_uri, d.published_valid_as_of
    FROM documents_chunk AS c
    JOIN documents_document AS d ON d.id = c.document_id
    WHERE c.embedding_model = %(model)s AND d.collection_id = ANY(%(cids)s)
      AND d.published_generation IS NOT NULL
      AND c.article = %(article)s AND (%(code)s::text IS NULL OR d.code = %(code)s)
    ORDER BY {order}
    LIMIT %(k)s
"""
# A bound ref keeps the article's chunk order; an unbound one spans every code, so the most
# similar article wins.
_BOUND_ORDER, _UNBOUND_ORDER = "d.id, c.ordinal", "score DESC, d.id, c.ordinal"


def article_lookup(
    refs: list[tuple[str | None, str]],
    *,
    collection_ids: list[int],
    embedding: list[float],
    embedding_model: str,
    unbound_limit: int = ARTICLE_LIMIT,
) -> list[RetrievedChunk]:
    """Chunks of the referenced articles, ref order, at most ARTICLE_LIMIT.

    Bound refs return all chunks in chunk order; unbound ones the `unbound_limit` most similar.
    """
    found: dict[int, RetrievedChunk] = {}
    with transaction.atomic(), connection.cursor() as cursor:
        cursor.execute("SET LOCAL statement_timeout = %s", [settings.RAG_RETRIEVAL_TIMEOUT_MS])
        for code, article in refs:
            cursor.execute(
                ARTICLE_SQL.format(order=_BOUND_ORDER if code else _UNBOUND_ORDER),
                {
                    "q": _vector_literal(embedding),
                    "model": embedding_model,
                    "cids": collection_ids,
                    "article": article,
                    "code": code,
                    "k": ARTICLE_LIMIT if code else unbound_limit,
                },
            )
            for row in cursor.fetchall():
                found.setdefault(
                    row[0],
                    RetrievedChunk(
                        chunk_id=row[0],
                        document_id=row[1],
                        title=row[2],
                        heading_path=row[3],
                        text=row[4],
                        url=row[5],
                        score=float(row[6]),
                        token_count=row[7],
                        source_uri=row[8],
                        valid_as_of=row[9],
                        bound_ref=bool(code),  # unbound refs are guesses across codes
                    ),
                )
    return list(found.values())[:ARTICLE_LIMIT]
