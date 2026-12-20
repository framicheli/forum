"""Cross-encoder reranking (E1): provider adapter, the shared ranking path, degradation."""

import json
from unittest import mock

import httpx
import pytest
from django.core.exceptions import ImproperlyConfigured

import providers
from config.security import check_rerank_batch
from documents.ingestion import ingest_document
from documents.models import Chunk, Document
from providers import PermanentProviderError, TransientProviderError
from providers.fake import FakeChat, FakeReranker
from providers.rerank import TeiReranker
from query.graph import PipelineConfig, build_query_graph
from query.retrieval import RetrievedChunk
from query.service import answer_question, get_ranker

from .conftest import CONTRACT_DOC, RIGHTS_DOC, word_count


def _ingest(make_document, embedder, content, uri):
    document = make_document(content, uri=uri)
    ingest_document(document.pk, embedder=embedder, count_tokens=len)


@pytest.fixture
def ranker(embedder):
    with mock.patch("query.service.get_embedding_provider", return_value=embedder):
        return get_ranker()


@pytest.mark.django_db
def test_rerank_reorders_candidates(make_document, embedder, collections, settings, ranker):
    settings.RAG_TEXT_WEIGHT = 0.0
    _ingest(make_document, embedder, "# A\n\nswallow flight speed\n", "upload:a.md")
    _ingest(make_document, embedder, "# B\n\nzebramarker\n", "upload:b.md")
    vector = embedder.embed_query("swallow flight speed")
    uploads = [collections["uploads"].pk]

    chunks, reranked = ranker("zebramarker", vector, 1, collection_ids=uploads)
    assert [c.source_uri for c in chunks] == ["upload:a.md"] and not reranked  # fused order

    settings.RERANK_PROVIDER = "fake"
    providers.get_rerank_provider.cache_clear()
    chunks, reranked = ranker("zebramarker", vector, 1, collection_ids=uploads)
    # B was outside the fused top_k: the reranker saw all candidates, then truncation.
    assert reranked and [c.source_uri for c in chunks] == ["upload:b.md"]
    assert chunks[0].rerank_score == 1.0


@pytest.mark.django_db
def test_named_article_stays_first_after_rerank(embedder, collections, settings, ranker):
    settings.RERANK_PROVIDER = "fake"
    codici = collections["codici"]
    model = f"{embedder.name}:{embedder.model}"
    q = embedder.embed_query("risoluzione per inadempimento")
    for uri, number, text in [
        ("normattiva:cc", "1453", "nothing in common"),
        ("normattiva:cc2", "9", "risoluzione per inadempimento"),
    ]:
        doc = Document.objects.create(
            source_uri=uri,
            collection=codici,
            code="cc",
            format="akn",
            status="ready",
            published_generation=1,
        )
        Chunk.objects.create(
            document=doc, ordinal=0, text=text, token_count=3, heading_path=f"Art. {number}",
            embedding=q, embedding_model=model, article=number,
        )  # fmt: skip
    chunks, reranked = ranker(
        "risoluzione per inadempimento art. 1453 c.c.", q, 5, collection_ids=[codici.pk]
    )
    assert reranked
    assert [c.source_uri for c in chunks] == ["normattiva:cc", "normattiva:cc2"]
    assert chunks[0].rerank_score is not None  # scored too, so the gate can read it


def _rc(chunk_id, score, rerank_score, bound_ref=False):
    return RetrievedChunk(chunk_id, 1, "T", "T > S", "text", "https://x/", score, 5, "", 0.0,
                          rerank_score, bound_ref)  # fmt: skip


def _graph(embedder, chat, chunks, reranked):
    return build_query_graph(
        chat=chat,
        embedder=embedder,
        ranker=lambda *_a, **_kw: (chunks, reranked),
        config=PipelineConfig(
            min_score=0.5, min_rerank_score=0.05, max_output_tokens=100, max_context_tokens=1000
        ),
    )


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("score", "rerank_score", "reranked", "found"),
    [
        (0.1, 0.9, True, True),  # weak cosine, strong rerank: answer
        (0.9, 0.01, True, False),  # strong cosine, rerank below RAG_MIN_RERANK_SCORE: refuse
        (0.9, None, False, True),  # degraded: the vector gate applies
    ],
)
def test_gate_reads_rerank_score_when_reranked(embedder, score, rerank_score, reranked, found):
    graph = build_query_graph(
        chat=FakeChat(),
        embedder=embedder,
        ranker=lambda *_a, **_kw: ([_rc(1, score, rerank_score)], reranked),
        config=PipelineConfig(
            min_score=0.5, min_rerank_score=0.05, max_output_tokens=100, max_context_tokens=1000
        ),
    )
    result = answer_question("q?", 5, graph=graph, collections=[])
    assert result.found is found and result.reranked is reranked


@pytest.mark.django_db
@pytest.mark.parametrize("reranked", [True, False])
def test_bound_article_is_never_gated_out_but_an_unbound_one_is(embedder, reranked):
    """The user named "art. 1453 c.c.": a low score must not drop it or refuse the question."""
    chat = FakeChat()
    bound = _rc(1, 0.0 if reranked else 0.1, 0.0, bound_ref=True)
    answer_question("q?", 5, graph=_graph(embedder, chat, [bound], reranked), collections=[])
    assert chat.calls[0][1][-1].content.count("<document id=") == 1

    chat = FakeChat()
    unbound = _rc(2, 0.1, 0.0)  # unbound pin ("art. 167"): a guess across codes
    strong = _rc(3, 0.9, 0.9)
    answer_question(
        "q?", 5, graph=_graph(embedder, chat, [unbound, strong], reranked), collections=[]
    )
    assert chat.calls[0][1][-1].content.count("<document id=") == 1  # unbound one filtered
    result = answer_question(
        "q?", 5, graph=_graph(embedder, FakeChat(), [unbound], reranked), collections=[]
    )
    assert not result.found


@pytest.mark.django_db
def test_reranker_failure_degrades_to_fused_order(
    client, make_document, embedder, settings, caplog, redis_up
):
    """Review Focus 3: a reranker outage answers from the fused ranking, it is not a 503."""
    settings.CHUNK_MIN_TOKENS = 5
    for uri, text in [("upload:rights.md", RIGHTS_DOC), ("upload:contract.md", CONTRACT_DOC)]:
        ingest_document(make_document(text, uri=uri).pk, embedder=embedder, count_tokens=word_count)
    settings.RERANK_PROVIDER = "fake"
    settings.RAG_MIN_RERANK_SCORE = 2.0  # unreachable: an answer proves the vector gate ran
    with (
        mock.patch.object(FakeReranker, "rerank", side_effect=TransientProviderError("timeout")),
        caplog.at_level("WARNING", logger="query.service"),
    ):
        response = client.post(
            "/api/query/",
            {"question": "Quando si chiede la risoluzione per inadempimento?", "top_k": 3},
            content_type="application/json",
        )
    assert response.status_code == 200
    body = response.json()
    assert body["found"] is True and body["usage"]["reranked"] is False
    assert body["citations"][0]["section"] == "Contratti > risoluzione"  # fused first
    assert any("rerank" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")
    ready = client.get("/readyz")
    assert ready.status_code == 200 and ready.json()["checks"]["rerank"] == "degraded"


def test_tei_request_shape_and_error_classification():
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json=[{"index": 1, "score": 0.9}, {"index": 0, "score": 0.2}])

    def tei(handler):
        provider = TeiReranker("http://reranker", 5)
        provider._http = httpx.Client(
            base_url="http://reranker", transport=httpx.MockTransport(handler)
        )
        return provider

    assert tei(handler).rerank("q", ["a", "b"]) == [0.2, 0.9]  # aligned with texts, not sorted
    assert seen == [("/rerank", {"query": "q", "texts": ["a", "b"], "raw_scores": False})]

    def fail(status):
        return lambda _r: httpx.Response(status, text="boom")

    def unreachable(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(TransientProviderError):
        tei(fail(503)).rerank("q", ["a"])
    with pytest.raises(TransientProviderError):
        tei(unreachable).rerank("q", ["a"])
    with pytest.raises(PermanentProviderError):
        tei(fail(413)).rerank("q", ["a"])


def test_malformed_tei_responses_are_transient():
    """A 200 with a broken body must degrade like an outage, not raise a 500."""

    def tei(response):
        provider = TeiReranker("http://reranker", 5)
        provider._http = httpx.Client(
            base_url="http://reranker", transport=httpx.MockTransport(lambda _r: response)
        )
        return provider

    for response in [
        httpx.Response(200, text="<html>proxy error</html>"),
        httpx.Response(200, json=[{"index": 0, "score": 0.5}]),  # too few scores
        httpx.Response(200, json=[{"index": 0}, {"index": 1, "score": 0.1}]),  # missing key
        httpx.Response(200, json=[{"index": 5, "score": 0.5}, {"index": 0, "score": 0.1}]),
        httpx.Response(200, json={"error": "x"}),
    ]:
        with pytest.raises(TransientProviderError):
            tei(response).rerank("q", ["a", "b"])


@pytest.mark.django_db
def test_short_score_list_degrades(make_document, embedder, collections, settings, ranker):
    _ingest(make_document, embedder, "# A\n\nswallow flight speed\n", "upload:a.md")
    settings.RERANK_PROVIDER = "fake"
    with mock.patch.object(FakeReranker, "rerank", return_value=[]):
        chunks, reranked = ranker(
            "swallow", embedder.embed_query("swallow"), 3,
            collection_ids=[collections["uploads"].pk],
        )  # fmt: skip
    assert not reranked and [c.source_uri for c in chunks] == ["upload:a.md"]


def test_tei_batch_cap_is_checked():
    check_rerank_batch(provider="tei", candidates=118, text_candidates=0)
    check_rerank_batch(provider="tei", candidates=50, text_candidates=10)
    check_rerank_batch(provider="none", candidates=500, text_candidates=500)
    with pytest.raises(ImproperlyConfigured, match="max-client-batch-size"):
        check_rerank_batch(provider="tei", candidates=119, text_candidates=0)
    with pytest.raises(ImproperlyConfigured, match="max-client-batch-size"):
        check_rerank_batch(provider="tei", candidates=100, text_candidates=20)


def test_fake_reranker_scores_word_overlap():
    assert FakeReranker().rerank("Zebra marker", ["zebra marker x", "zebra", "none"]) == [
        1.0,
        0.5,
        0.0,
    ]


def _hit(chunk_id: int, text: str, score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(chunk_id, 1, "T", "", text, "", score)


@pytest.fixture
def text_only_hit(settings):
    """The vector leg finds two decoys; only the full-text leg finds the zebra article."""
    settings.RAG_CANDIDATES = 2
    settings.RAG_TEXT_WEIGHT = 0.0
    settings.RAG_TEXT_RERANK_CANDIDATES = 5
    settings.RERANK_PROVIDER = "fake"
    vector = [_hit(1, "nothing relevant", 0.9), _hit(2, "still nothing", 0.8)]
    with (
        mock.patch("query.service.vector_search", return_value=vector),
        mock.patch(
            "query.service.text_search", return_value=[_hit(1, "nothing"), _hit(3, "zebra marker")]
        ),
    ):
        yield


@pytest.mark.django_db
def test_text_only_hit_reaches_rerank_pool(text_only_hit, collections, embedder, ranker):
    chunks, reranked = ranker(
        "zebra marker", embedder.embed_query("zebra marker"), 3,
        collection_ids=[collections["uploads"].pk],
    )  # fmt: skip
    assert reranked
    assert chunks[0].chunk_id == 3 and chunks[0].rerank_score == 1.0
    assert [c.chunk_id for c in chunks].count(1) == 1  # de-duplicated against the fused list


@pytest.mark.django_db
def test_text_extras_dropped_when_rerank_fails(text_only_hit, collections, embedder, ranker):
    with mock.patch.object(FakeReranker, "rerank", side_effect=TransientProviderError("down")):
        chunks, reranked = ranker(
            "zebra marker", embedder.embed_query("zebra marker"), 3,
            collection_ids=[collections["uploads"].pk],
        )  # fmt: skip
    assert not reranked and [c.chunk_id for c in chunks] == [1, 2]  # no cosine-less extras


@pytest.mark.django_db
def test_text_rerank_candidates_off_changes_nothing(collections, embedder, settings, ranker):
    settings.RAG_TEXT_WEIGHT = 0.0
    settings.RAG_TEXT_RERANK_CANDIDATES = 0
    settings.RERANK_PROVIDER = "fake"
    with mock.patch("query.service.text_search", side_effect=AssertionError("text leg ran")):
        ranker(
            "zebra", embedder.embed_query("zebra"), 3, collection_ids=[collections["uploads"].pk]
        )
