import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import IntegrityError, connection, transaction
from django.db.migrations.executor import MigrationExecutor

from documents.ingestion import ingest_document
from documents.models import Collection, Document
from query.models import QueryLog

from .conftest import CONTRACT_DOC, RIGHTS_DOC, word_count


@pytest.mark.django_db
def test_query_is_restricted_to_requested_collections(client, make_document, embedder, settings):
    settings.CHUNK_MIN_TOKENS = 5
    for text, uri, col in [
        (RIGHTS_DOC, "d:rights", "commentari"),
        (CONTRACT_DOC, "u:contract", "uploads"),
    ]:
        doc = make_document(text, uri=uri, collection=col)
        ingest_document(doc.pk, embedder=embedder, count_tokens=word_count)

    def cited_titles(**extra):
        response = client.post(
            "/api/query/",
            {"question": "risoluzione e uguaglianza", "top_k": 6, **extra},
            content_type="application/json",
        )
        assert response.status_code == 200
        return {c["title"] for c in response.json()["citations"]}

    assert cited_titles(collections=["uploads"]) <= {"Contratti"}
    assert cited_titles(collections=["commentari"]) <= {"Costituzione"}
    assert cited_titles(collections=["codici"]) == set()
    assert cited_titles()  # every collection by default
    assert sorted(QueryLog.objects.latest("id").collection_slugs) == [
        "codici",
        "commentari",
        "uploads",
    ]
    bad = client.post(
        "/api/query/",
        {"question": "anything", "collections": ["nope"]},
        content_type="application/json",
    )
    assert bad.status_code == 403  # unknown looks like unreadable


@pytest.mark.django_db
def test_same_source_uri_may_exist_in_two_collections(collections):
    a = Document.objects.create(source_uri="x", format="text", collection=collections["codici"])
    b = Document.objects.create(source_uri="x", format="text", collection=collections["uploads"])
    assert a.pk != b.pk
    with pytest.raises(IntegrityError), transaction.atomic():
        Document.objects.create(source_uri="x", format="text", collection=collections["uploads"])


@pytest.mark.django_db
def test_upload_defaults_to_uploads_and_rejects_unknown_collection(client, make_api_key):
    make_api_key("w", write=["uploads", "commentari"])

    def post(**extra):
        f = SimpleUploadedFile("a.md", b"# hi\n\ntext")
        return client.post(
            "/api/documents/", {"file": f, "key": "a", **extra}, HTTP_AUTHORIZATION="Bearer w"
        )

    assert post().json()["collection"] == "uploads"
    assert post(collection="commentari").json()["collection"] == "commentari"
    assert post(collection="nope").status_code == 403  # unknown looks like unwritable


@pytest.mark.django_db(transaction=True, serialized_rollback=True)
def test_migration_assigns_existing_documents():
    executor = MigrationExecutor(connection)
    executor.migrate([("documents", "0003_document_generation")])
    old = executor.loader.project_state([("documents", "0003_document_generation")]).apps
    OldDocument = old.get_model("documents", "Document")
    for uri in ("normattiva:urn:x", "upload:sha256:abc"):
        OldDocument.objects.create(source_uri=uri, format="text")

    executor = MigrationExecutor(connection)
    executor.migrate(executor.loader.graph.leaf_nodes())
    got = dict(Document.objects.values_list("source_uri", "collection__slug"))
    assert got == {
        "normattiva:urn:x": "codici",
        "upload:sha256:abc": "uploads",
    }
    assert set(Collection.objects.values_list("slug", flat=True)) == {"codici", "uploads"}
    codici = Collection.objects.get(slug="codici")
    assert (codici.language, codici.public) == ("italian", True)
    uploads = Collection.objects.get(slug="uploads")
    assert (uploads.language, uploads.public) == ("english", False)
