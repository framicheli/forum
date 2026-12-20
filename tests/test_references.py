from __future__ import annotations

from unittest import mock

import pytest

from documents.models import Chunk, Document
from query.references import parse_refs
from query.service import get_ranker


@pytest.mark.parametrize(
    ("question", "refs"),
    [
        ("art. 1453 c.c.", [("cc", "1453")]),
        ("articolo 2-quinquies codice privacy", [("privacy", "2quinquies")]),
        ("art. 10 c.p.c.", [("cpc", "10")]),  # not cp
        ("art. 612-bis c.p.", [("cp", "612bis")]),
        ("art. 612 bis cod. pen.", [("cp", "612bis")]),
        ("Art 5 del codice della strada", [("strada", "5")]),
        ("art. 1453", [(None, "1453")]),
        ("art. 1453 e art. 1454 c.c.", [(None, "1453"), ("cc", "1454")]),
        ("nessun articolo", []),
        ("cosa dice l'art. 3 sul cadere?", [(None, "3")]),  # "cad" inside "cadere"
        ("art. 167 del codice in materia di protezione dei dati personali", [("privacy", "167")]),
        ("art. 167 codice della privacy", [("privacy", "167")]),
        ("art. 5 codice dell'amministrazione digitale", [("cad", "5")]),
        ("art. 5 codice amministrazione digitale", [("cad", "5")]),
        ("art. 5 codice di procedura penale", [(None, "5")]),  # not in the corpus, never cp
        ("Art. 3 Cost.", [("cost", "3")]),
        ("articolo 32 della Costituzione", [("cost", "32")]),
        ("art. 832 c.c. e art. 42 Cost.", [("cc", "832"), ("cost", "42")]),
        ("art. 3 costi", [(None, "3")]),
        ("art. 3 cds", [("strada", "3")]),
        ("art. 3 scds", [(None, "3")]),
        ("art. 3 " + "x" * 41 + " c.c.", [(None, "3")]),  # alias beyond 40 chars
    ],
)
def test_parse_refs(question, refs):
    assert parse_refs(question) == refs


def _article(collection, code, uri, number, vector, model, ordinals=1):
    doc = Document.objects.create(
        source_uri=uri,
        collection=collection,
        code=code,
        format="akn",
        status="ready",
        published_generation=1,
    )
    Chunk.objects.bulk_create(
        Chunk(
            document=doc, ordinal=i, text=f"art {number} parte {i}", token_count=3,
            heading_path=f"Art. {number}", embedding=vector, embedding_model=model,
            article=number,
        )
        for i in range(ordinals)
    )  # fmt: skip
    return doc


@pytest.fixture
def retrieve(embedder):
    with mock.patch("query.service.get_embedding_provider", return_value=embedder):
        rank = get_ranker()
    return lambda *args, **kwargs: rank(*args, **kwargs)[0]


@pytest.mark.django_db
def test_explicit_reference_puts_the_article_first(retrieve, embedder, collections):
    codici = collections["codici"]
    model = f"{embedder.name}:{embedder.model}"
    q = embedder.embed_query("risoluzione per inadempimento")
    far = embedder.embed_query("risoluzione unrelated text")
    _article(codici, "cc", "normattiva:cc", "9", q, model)  # best vector hit, wrong article
    _article(codici, "cc", "normattiva:cc2", "1453", far, model, ordinals=3)
    _article(codici, "cp", "normattiva:cp", "1453", far, model)  # same number, other code
    chunks = retrieve(
        "risoluzione per inadempimento art. 1453 c.c.", q, 5, collection_ids=[codici.pk]
    )
    first = chunks[:3]
    assert [(c.source_uri, c.heading_path) for c in first] == [("normattiva:cc2", "Art. 1453")] * 3
    assert all(c.score != 0.0 for c in first)  # real cosine, not zeroed
    assert all(c.bound_ref for c in first)  # named with its code: exempt from the gate
    assert not any(c.bound_ref for c in chunks[3:])
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert any(c.source_uri == "normattiva:cc" for c in chunks[3:])
    assert len(retrieve("art. 1453 c.c.", q, 2, collection_ids=[codici.pk])) == 2  # top_k wins


@pytest.mark.django_db
def test_constitution_and_civil_code_references_respect_access(retrieve, embedder, collections):
    codici = collections["codici"]
    model = f"{embedder.name}:{embedder.model}"
    v = embedder.embed_query("proprietà")
    _article(codici, "cc", "cc-wrong", "42", v, model)
    _article(codici, "cc", "cc-right", "832", v, model)
    _article(codici, "cost", "constitution", "42", v, model)
    _article(collections["commentari"], "cost", "other-collection", "42", v, model)
    hits = retrieve("art. 832 c.c. e art. 42 Cost.", v, 5, collection_ids=[codici.pk])
    assert {c.source_uri for c in hits if c.bound_ref} == {"cc-right", "constitution"}
    assert all(c.source_uri != "other-collection" for c in hits)


@pytest.mark.django_db
def test_unbound_reference_matches_any_code(retrieve, embedder, collections):
    codici = collections["codici"]
    model = f"{embedder.name}:{embedder.model}"
    v = embedder.embed_query("x")
    _article(codici, "cp", "normattiva:cp", "612bis", v, model)
    chunks = retrieve("art. 612 bis", v, 3, collection_ids=[codici.pk])
    assert chunks[0].source_uri == "normattiva:cp"
    assert not chunks[0].bound_ref  # a guess across codes: the gate still applies


@pytest.mark.django_db
def test_nonexistent_article_falls_back_to_hybrid(retrieve, embedder, collections):
    codici = collections["codici"]
    model = f"{embedder.name}:{embedder.model}"
    v = embedder.embed_query("risoluzione")
    _article(codici, "cc", "normattiva:cc", "1453", v, model)
    chunks = retrieve("art. 99999 c.c. risoluzione", v, 5, collection_ids=[codici.pk])
    assert [c.source_uri for c in chunks] == ["normattiva:cc"]


@pytest.mark.django_db
def test_unbound_reference_prefers_similar_article_and_leaves_room(retrieve, embedder, collections):
    codici = collections["codici"]
    model = f"{embedder.name}:{embedder.model}"
    q = embedder.embed_query("trattamento illecito di dati")
    near, far = q, embedder.embed_query("trattamento qualcosa altro")
    _article(codici, "cc", "normattiva:cc", "167", far, model)  # lower doc id, less similar
    _article(codici, "privacy", "normattiva:privacy", "167", near, model)
    _article(codici, "cp", "normattiva:cp", "167", far, model)
    _article(codici, "cad", "normattiva:cad", "1", embedder.embed_query("dati"), model)
    chunks = retrieve("trattamento illecito di dati art. 167", q, 4, collection_ids=[codici.pk])
    assert chunks[0].source_uri == "normattiva:privacy"
    assert len(chunks) == 4 and any(c.heading_path == "Art. 1" for c in chunks)
