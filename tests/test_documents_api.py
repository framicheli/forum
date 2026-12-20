from unittest import mock

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from kombu.exceptions import OperationalError

from documents.models import Document

pytestmark = pytest.mark.django_db


def upload(client, name="notes.md", content=b"# Notes\n\nHello.", **extra):
    data = {"file": SimpleUploadedFile(name, content), **extra}
    return client.post("/api/documents/", data)


def test_upload_queues_ingestion_after_commit(client, django_capture_on_commit_callbacks):
    with (
        mock.patch("documents.tasks.ingest_document.delay") as delay,
        django_capture_on_commit_callbacks(execute=True),
    ):
        response = upload(client)

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["format"] == "markdown"
    assert response["Location"] == f"/api/documents/{body['id']}/"
    delay.assert_called_once_with(body["id"], 1)


def test_same_name_different_content_creates_separate_documents(client):
    with mock.patch("documents.tasks.ingest_document.delay"):
        first = upload(client).json()
        second = upload(client, content=b"# Notes\n\nChanged.").json()
    assert second["id"] != first["id"]
    assert Document.objects.count() == 2


def test_same_key_updates_the_document(client):
    with mock.patch("documents.tasks.ingest_document.delay"):
        first = upload(client, key="notes").json()
        second = upload(client, content=b"# Notes\n\nChanged.", key="notes").json()
    assert second["id"] == first["id"]
    assert first["source_uri"] == "upload:key:notes"
    assert Document.objects.count() == 1


def test_identical_content_is_deduplicated(client):
    with mock.patch("documents.tasks.ingest_document.delay"):
        first = upload(client).json()
        second = upload(client, name="other.md").json()
    assert second["id"] == first["id"]
    assert first["source_uri"].startswith("upload:sha256:")


def test_key_with_url_is_rejected(client):
    response = client.post(
        "/api/documents/",
        {"url": "https://example.com/a.html", "key": "k"},
        content_type="application/json",
    )
    assert response.status_code == 400


def test_resubmission_bumps_the_generation(client, django_capture_on_commit_callbacks):
    with (
        mock.patch("documents.tasks.ingest_document.delay") as delay,
        django_capture_on_commit_callbacks(execute=True),
    ):
        first = upload(client, key="notes").json()
        upload(client, content=b"# Notes\n\nChanged.", key="notes")
    assert delay.call_args_list[-1] == mock.call(first["id"], 2)


def test_url_submission(client):
    with mock.patch("documents.tasks.ingest_document.delay"):
        response = client.post(
            "/api/documents/",
            {"url": "https://example.com/guide.html"},
            content_type="application/json",
        )
    assert response.status_code == 202
    body = response.json()
    assert body["source_url"] == "https://example.com/guide.html"
    assert body["format"] == "html"


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"url": "ftp://example.com/x"},
        {"url": "https://example.com/a", "file": SimpleUploadedFile("a.md", b"x")},
        {"file": SimpleUploadedFile("malware.exe", b"MZ")},
    ],
)
def test_invalid_submissions_are_rejected(client, data):
    assert client.post("/api/documents/", data).status_code == 400


def test_status_endpoint(client):
    with mock.patch("documents.tasks.ingest_document.delay"):
        created = upload(client).json()
    response = client.get(f"/api/documents/{created['id']}/")
    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    assert client.get("/api/documents/999999/").status_code == 404


def test_upload_is_accepted_when_the_broker_is_down(client, django_capture_on_commit_callbacks):
    with (
        mock.patch("documents.tasks.ingest_document.delay", side_effect=OperationalError("down")),
        django_capture_on_commit_callbacks(execute=True),
    ):
        response = upload(client)
    assert response.status_code == 202
    assert Document.objects.get().status == Document.Status.QUEUED


def test_url_without_extension_leaves_format_for_sniffing(client):
    with mock.patch("documents.tasks.ingest_document.delay"):
        response = client.post("/api/documents/", {"url": "https://example.com/download/123"})
    assert response.status_code == 202
    assert response.json()["format"] == ""


def test_delete_removes_chunks_and_file_after_commit(
    client, make_document, embedder, django_capture_on_commit_callbacks
):
    from django.core.files.storage import default_storage

    from documents.ingestion import ingest_document
    from documents.models import Chunk

    document = make_document("# Notes\n\nHello there.")
    ingest_document(document.pk, embedder=embedder)
    name = document.file.name
    assert Chunk.objects.filter(document=document).exists()

    with django_capture_on_commit_callbacks(execute=False) as callbacks:
        response = client.delete(f"/api/documents/{document.pk}/")
    assert response.status_code == 204
    assert not Document.objects.filter(pk=document.pk).exists()
    assert not Chunk.objects.exists()
    assert default_storage.exists(name)  # only removed once the transaction commits
    for callback in callbacks:
        callback()
    assert not default_storage.exists(name)
    assert client.delete(f"/api/documents/{document.pk}/").status_code == 404


def test_ingestion_of_a_deleted_document_is_skipped(make_document, embedder, settings):
    settings.EMBEDDING_CONCURRENCY = 1  # the embedder here touches the test DB connection
    from documents import ingestion
    from documents.models import Chunk
    from documents.services import delete_document

    # Deleted before the task starts.
    gone = make_document("# Notes\n\nHello there.", uri="u:gone")
    pk, generation = gone.pk, gone.generation
    delete_document(gone)
    assert ingestion.ingest_document(pk, generation, embedder=embedder).outcome in {
        ingestion.Outcome.SKIPPED,
        ingestion.Outcome.SUPERSEDED,
    }
    from documents.tasks import ingest_document as task

    assert task.apply(args=(pk, generation)).get() == "skipped"
    assert task.apply(args=(pk,)).get() == "skipped"  # legacy message without a generation

    # Deleted mid-run, while the embedder is working.
    doomed = make_document("# Notes\n\nHello there.", uri="u:doomed")
    original = embedder.embed_documents

    def embed_then_delete(texts):
        vectors = original(texts)
        delete_document(Document.objects.get(pk=doomed.pk))
        return vectors

    embedder.embed_documents = embed_then_delete
    result = ingestion.ingest_document(doomed.pk, doomed.generation, embedder=embedder)
    assert result.outcome == ingestion.Outcome.SUPERSEDED
    assert not Chunk.objects.exists()
    assert not Document.objects.filter(pk=doomed.pk).exists()


def test_delete_of_a_collectionless_document_is_404(client, make_api_key, make_document):
    make_api_key("writer-key-123", read=["uploads"], write=["uploads"])
    document = make_document("# hi")
    Document.objects.filter(pk=document.pk).update(collection=None)
    response = client.delete(
        f"/api/documents/{document.pk}/", HTTP_AUTHORIZATION="Bearer writer-key-123"
    )
    assert response.status_code == 404
    assert Document.objects.filter(pk=document.pk).exists()


def test_delete_document_tolerates_a_row_already_gone(make_document):
    from documents.services import delete_document

    document = make_document("# hi")
    Document.objects.filter(pk=document.pk).delete()
    delete_document(document)  # no IntegrityError / DoesNotExist
