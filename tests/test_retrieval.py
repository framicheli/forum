from __future__ import annotations

import random
import re
from unittest import mock

import pytest
from django.core.exceptions import ImproperlyConfigured
from django.core.management import call_command
from django.db import connection

from config.security import check_candidates
from documents.ingestion import ingest_document
from documents.models import Chunk, Document
from query.fusion import fuse
from query.retrieval import RetrievedChunk, text_search, vector_search
from query.service import get_ranker

pytestmark = pytest.mark.django_db


def _ingest(make_document, embedder, content, **kw):
    document = make_document(content, **kw)
    ingest_document(document.pk, embedder=embedder, count_tokens=len)
    return document


def _model(embedder) -> str:
    return f"{embedder.name}:{embedder.model}"


def test_text_search_matches_italian_inflections(make_document, embedder, collections):
    doc = _ingest(
        make_document,
        embedder,
        "# Contratti\n\n## Art. 1453\n\nLa risoluzione del contratto per inadempimento.\n",
        uri="upload:it.md",
        collection="codici",
    )
    # "risoluzioni" not "risolvere": the Italian stemmer maps risoluzione/risoluzioni to
    # 'risolu' but risolvere to 'risolv' (different stems).
    hits = text_search(
        "risoluzioni", 5, collection_ids=[collections["codici"].pk],
        language="italian", embedding_model=_model(embedder),
    )  # fmt: skip
    assert [h.document_id for h in hits] == [doc.pk]
    assert hits[0].source_uri == "upload:it.md" and "risoluzione" in hits[0].text


def test_text_search_or_semantics_and_phrases(make_document, embedder, collections):
    _ingest(
        make_document, embedder,
        "# Contratti\n\n## Art. 1453\n\nLa risoluzione del contratto per inadempimento.\n",
        uri="upload:it.md", collection="codici",
    )  # fmt: skip
    kw = {"collection_ids": [collections["codici"].pk], "embedding_model": _model(embedder)}
    # "astronave" matches nothing; with AND semantics the chunk would be missed.
    assert text_search("risoluzione contratto astronave", 5, language="italian", **kw)  # type: ignore[arg-type]
    # Quoted phrase: adjacent words match, reversed order does not.
    assert text_search('"risoluzione del contratto"', 5, language="italian", **kw)  # type: ignore[arg-type]
    assert not text_search('"contratto risoluzione"', 5, language="italian", **kw)  # type: ignore[arg-type]


def test_text_search_respects_collections(make_document, embedder, collections):
    _ingest(make_document, embedder, "# A\n\nswallow flight speed\n", uri="upload:a.md")
    _ingest(
        make_document, embedder, "# B\n\nswallow flight speed\n",
        uri="commentari:b", collection="commentari",
    )  # fmt: skip
    model = _model(embedder)
    only_uploads = text_search(
        "swallow", 5, collection_ids=[collections["uploads"].pk],
        language="english", embedding_model=model,
    )  # fmt: skip
    assert {h.source_uri for h in only_uploads} == {"upload:a.md"}
    assert (
        text_search("swallow", 5, collection_ids=[], language="english", embedding_model=model)
        == []
    )


def test_text_search_stopword_only_and_bad_language(embedder, collections):
    cids, model = [collections["uploads"].pk], _model(embedder)
    assert (
        text_search("the of and", 5, collection_ids=cids, language="english", embedding_model=model)
        == []
    )
    with pytest.raises(ValueError):
        text_search(
            "x", 5, collection_ids=cids, language="english'; drop table x;--", embedding_model=model
        )


def test_backfill_populates_existing_chunks(make_document, embedder, collections):
    _ingest(make_document, embedder, "# A\n\nswallow flight speed\n")
    Chunk.objects.update(search_vector=None)
    assert Chunk.objects.filter(search_vector__isnull=True).exists()
    call_command("backfill_search_vectors")
    assert not Chunk.objects.filter(search_vector__isnull=True).exists()
    hits = text_search(
        "swallow", 5, collection_ids=[collections["uploads"].pk],
        language="english", embedding_model=_model(embedder),
    )  # fmt: skip
    assert len(hits) == 1


def test_ingestion_sets_search_vector(make_document, embedder):
    _ingest(make_document, embedder, "# A\n\nswallow flight speed\n")
    assert not Chunk.objects.filter(search_vector__isnull=True).exists()


def test_text_search_ignores_negation(make_document, embedder, collections):
    _ingest(
        make_document, embedder, "# A\n\nrisoluzione del contratto\n",
        uri="upload:a.md", collection="codici",
    )  # fmt: skip
    _ingest(
        make_document, embedder, "# B\n\nvolo della rondine\n",
        uri="upload:b.md", collection="codici",
    )  # fmt: skip
    kw = {"collection_ids": [collections["codici"].pk], "embedding_model": _model(embedder)}
    hits = text_search("risoluzione -contratto", 5, language="italian", **kw)  # type: ignore[arg-type]
    assert [h.source_uri for h in hits] == ["upload:a.md"]
    hits = text_search("risoluzione (-contratto)", 5, language="italian", **kw)  # type: ignore[arg-type]
    assert [h.source_uri for h in hits] == ["upload:a.md"]
    assert text_search("-foo", 5, language="italian", **kw) == []  # type: ignore[arg-type]


def test_rank_guard_drops_negation_only_matches(make_document, embedder, collections, monkeypatch):
    """With the regex disabled, `!'foo'` matches every chunk at rank 0; the SQL guard drops them."""
    monkeypatch.setattr("query.retrieval._NEGATION", re.compile(r"(?!)()"))
    _ingest(
        make_document, embedder, "# A\n\nrisoluzione del contratto\n",
        uri="upload:a.md", collection="codici",
    )  # fmt: skip
    kw = {"collection_ids": [collections["codici"].pk], "embedding_model": _model(embedder)}
    assert text_search("-foo", 5, language="italian", **kw) == []  # type: ignore[arg-type]
    hits = text_search("risoluzione (-contratto)", 5, language="italian", **kw)  # type: ignore[arg-type]
    assert [h.source_uri for h in hits] == ["upload:a.md"]


@pytest.mark.parametrize(
    "question",
    ["a & b", "!x", '"unclosed', ":*", "'", "...", "a\\", "( ) <-> |", "x' & 'y", '"a & b" c'],
)
def test_text_search_never_raises(embedder, collections, question):
    hits = text_search(
        question, 5, collection_ids=[collections["uploads"].pk],
        language="english", embedding_model=_model(embedder),
    )  # fmt: skip
    assert isinstance(hits, list)


# --- fusion and the hybrid retriever (D2) -----------------------------------


def _rc(chunk_id: int, score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(chunk_id, 1, "T", "", "", "", score)


def test_rrf_on_a_hand_computed_example():
    vector = [_rc(1, 0.9), _rc(2, 0.8), _rc(3, 0.7)]
    text = [_rc(3), _rc(4), _rc(1)]
    fused = fuse([vector, text], k=60, limit=3)
    # 1: 1/61 + 1/63; 3: 1/63 + 1/61 (tie, first seen wins); 2: 1/62; 4: 1/62
    assert [c.chunk_id for c in fused] == [1, 3, 2]
    assert fused[0].fused_score == pytest.approx(1 / 61 + 1 / 63)
    assert fused[2].fused_score == pytest.approx(1 / 62)


def test_fusion_weights_scale_each_leg():
    rankings = [[_rc(1, 0.9), _rc(2, 0.8), _rc(3, 0.7)], [_rc(3)]]
    assert [c.chunk_id for c in fuse(rankings, limit=3)] == [3, 1, 2]  # 1/63 + 1/61 wins
    fused = fuse(rankings, limit=3, weights=[1.0, 0.25])
    assert fused[0].chunk_id == 3 and fused[0].fused_score == pytest.approx(1 / 63 + 0.25 / 61)
    assert [c.chunk_id for c in fuse(rankings, limit=3, weights=[1.0, 0.0])] == [1, 2, 3]


def test_fusion_deduplicates_and_keeps_vector_score():
    fused = fuse([[_rc(1, 0.8), _rc(2, 0.6)], [_rc(2), _rc(3)]], limit=10)
    assert [c.chunk_id for c in fused] == [2, 1, 3]
    assert [c.score for c in fused] == [0.6, 0.8, 0.0]  # text-only chunk: no cosine


def test_vector_leg_returns_all_candidates_above_40(make_document, embedder, settings):
    settings.RAG_HNSW_EF_SEARCH = 100
    document = make_document("# x\n")
    Document.objects.filter(pk=document.pk).update(published_generation=document.generation)
    rng = random.Random(0)
    model = _model(embedder)
    Chunk.objects.bulk_create(
        Chunk(
            document=document, ordinal=i, text=f"c{i}", token_count=1, embedding_model=model,
            embedding=[rng.uniform(-1, 1) for _ in range(settings.EMBEDDING_DIM)],
        )
        for i in range(60)
    )  # fmt: skip
    with connection.cursor() as cursor:
        # 60 rows: force the HNSW plan the planner picks on a real corpus
        cursor.execute("SET LOCAL enable_seqscan = off; SET LOCAL enable_sort = off")
    query = [rng.uniform(-1, 1) for _ in range(settings.EMBEDDING_DIM)]
    hits = vector_search(query, 50, embedding_model=model, collection_ids=[document.collection_id])
    assert len(hits) == 50
    # iterative_scan alone would also lift the cap: pin ef_search too (SET LOCAL outlives the
    # savepoint, so the test transaction still shows it).
    with connection.cursor() as cursor:
        cursor.execute("SHOW hnsw.ef_search")
        assert cursor.fetchone()[0] == "100"


def test_ef_search_below_candidates_is_a_config_error():
    with pytest.raises(ImproperlyConfigured, match="RAG_HNSW_EF_SEARCH"):
        check_candidates(candidates=50, ef_search=40)
    check_candidates(candidates=50, ef_search=50)


def test_hybrid_retriever_adds_text_only_hits_with_zero_cosine(
    make_document, embedder, collections, settings
):
    settings.RAG_CANDIDATES = 1
    settings.RAG_TEXT_WEIGHT = 1.0
    _ingest(make_document, embedder, "# A\n\nswallow flight speed\n", uri="upload:a.md")
    _ingest(make_document, embedder, "# B\n\nzebramarker\n", uri="upload:b.md")
    with mock.patch("query.service.get_embedding_provider", return_value=embedder):
        rank = get_ranker()
    chunks, _ = rank(
        "zebramarker", embedder.embed_query("swallow flight speed"), 2,
        collection_ids=[collections["uploads"].pk],
    )  # fmt: skip
    by_uri = {c.source_uri: c for c in chunks}
    assert set(by_uri) == {"upload:a.md", "upload:b.md"}
    assert by_uri["upload:b.md"].score == 0.0 and by_uri["upload:a.md"].score > 0
    assert all(c.fused_score > 0 for c in chunks)


def test_text_weight_zero_skips_the_text_query(make_document, embedder, collections, settings):
    settings.RAG_TEXT_WEIGHT = 0.0
    _ingest(make_document, embedder, "# A\n\nswallow flight speed\n", uri="upload:a.md")
    with (
        mock.patch("query.service.get_embedding_provider", return_value=embedder),
        mock.patch("query.service.text_search") as text,
    ):
        chunks, _ = get_ranker()(
            "swallow",
            embedder.embed_query("swallow"),
            5,
            collection_ids=[collections["uploads"].pk],
        )
    text.assert_not_called()
    assert [c.source_uri for c in chunks] == ["upload:a.md"]


def test_small_candidate_count_does_not_cap_top_k(make_document, embedder, collections, settings):
    settings.RAG_CANDIDATES, settings.RAG_TEXT_WEIGHT = 1, 0.0
    _ingest(make_document, embedder, "# A\n\nswallow flight speed\n", uri="upload:a.md")
    _ingest(make_document, embedder, "# B\n\nzebramarker\n", uri="upload:b.md")
    with mock.patch("query.service.get_embedding_provider", return_value=embedder):
        chunks, _ = get_ranker()(
            "q", embedder.embed_query("swallow"), 2, collection_ids=[collections["uploads"].pk]
        )
    assert len(chunks) == 2
