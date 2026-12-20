import threading
from datetime import date, timedelta
from unittest import mock

import pytest
from celery.exceptions import Retry, SoftTimeLimitExceeded
from django.conf import settings
from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.core.management import call_command
from django.db import transaction
from django.db.models import F
from django.utils import timezone

from documents import ingestion
from documents.ingestion import Outcome, ingest_document
from documents.models import Chunk, Document
from documents.services import resubmit
from documents.tasks import ingest_document as ingest_task
from documents.tasks import reconcile_ingestion
from providers import EmbeddingProvider, TransientProviderError
from query.retrieval import vector_search

from .conftest import RIGHTS_DOC, word_count
from .test_akn import ATTACHMENTS_XML

pytestmark = pytest.mark.django_db


def test_ingest_creates_chunks_with_anchored_urls(make_document, embedder):
    document = make_document(RIGHTS_DOC)

    result = ingest_document(document.pk, embedder=embedder, count_tokens=word_count)

    document.refresh_from_db()
    assert result.outcome is Outcome.INGESTED
    assert document.status == Document.Status.READY
    assert document.title == "Costituzione"
    assert document.chunk_count == result.chunk_count == Chunk.objects.count() > 0
    chunk = Chunk.objects.get(document=document)
    assert chunk.embedding_model == "fake:hashing-v1"
    assert len(chunk.embedding) == settings.EMBEDDING_DIM == 1024
    assert chunk.source_url.startswith("https://example.com/doc/")


def test_reingesting_unchanged_content_is_a_no_op(make_document, embedder):
    document = make_document(RIGHTS_DOC)
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)
    chunk_ids = list(Chunk.objects.values_list("id", flat=True))

    Document.objects.filter(pk=document.pk).update(status=Document.Status.QUEUED)
    spy = _spy(embedder)
    result = ingest_document(document.pk, embedder=spy, count_tokens=word_count)

    assert result.outcome is Outcome.UNCHANGED
    spy.embed_documents.assert_not_called()
    assert list(Chunk.objects.values_list("id", flat=True)) == chunk_ids


def test_changed_content_replaces_chunks(make_document, embedder):
    document = make_document(RIGHTS_DOC)
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)

    _resubmit_content(document, "# New\n\nCompletely different text.")
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)

    texts = list(Chunk.objects.values_list("text", flat=True))
    assert texts == ["Completely different text."]


def test_a_document_already_processing_is_not_claimed_twice(make_document, embedder):
    document = make_document(RIGHTS_DOC)
    claimed = ingestion.claim(document.pk)
    assert claimed is not None and claimed.generation == 1
    result = ingest_document(document.pk, embedder=embedder)
    assert result.outcome is Outcome.SKIPPED


def test_task_requeues_and_retries_on_transient_errors(make_document):
    document = make_document(RIGHTS_DOC)

    def fail_transiently(*args, on_claim, **kwargs):
        claimed = ingestion.claim(document.pk)
        assert claimed is not None
        on_claim(claimed)
        raise TransientProviderError("429 rate limited")

    failing = mock.Mock(side_effect=fail_transiently)
    with (
        mock.patch.object(ingestion, "ingest_document", failing),
        mock.patch.object(ingest_task, "retry", side_effect=Retry()) as retry,
        pytest.raises(Retry),
    ):
        ingest_task.apply(args=(document.pk,), throw=True)

    retry.assert_called_once()
    assert retry.call_args.kwargs["countdown"] >= 0
    document.refresh_from_db()
    assert document.status == Document.Status.QUEUED
    assert "Retrying" in document.error


def test_task_marks_unparseable_documents_failed(make_document):
    document = make_document(b".. toctree::\n\n   a\n", fmt="rst")
    assert ingest_task.apply(args=(document.pk,)).get() == "failed"
    document.refresh_from_db()
    assert document.status == Document.Status.FAILED
    assert "no extractable text" in document.error


ACT_URL = "https://www.normattiva.it/uri-res/N2Ls?urn:nir:stato:regio.decreto:1942-03-16;262"


def test_akn_ingests_one_chunk_per_article_with_deep_links(make_document, embedder, settings):
    settings.CHUNK_MIN_TOKENS = 150  # short articles must not be merged anyway
    document = make_document(
        ATTACHMENTS_XML,
        fmt="akn",
        uri="normattiva:urn:nir:stato:regio.decreto:1942-03-16;262",
        source_url=ACT_URL,
    )
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)

    chunks = Chunk.objects.filter(document=document).order_by("ordinal")
    assert [c.source_url for c in chunks] == [
        f"{ACT_URL}~art1",
        f"{ACT_URL}:1~art12",
        f"{ACT_URL}:2~art1453",
        f"{ACT_URL}:2~art734bis",
    ]
    assert chunks[2].heading_path == (
        "CODICE CIVILE > Art. 1453 (Risolubilita' del contratto per inadempimento)"
    )


@pytest.mark.parametrize(
    ("url", "anchor", "fmt", "expected"),
    [
        (
            "https://x.it/N2Ls?urn:a;262",
            ":2~art1453",
            "akn",
            "https://x.it/N2Ls?urn:a;262:2~art1453",
        ),
        ("https://x.it/N2Ls?urn:a;196", "~art2", "akn", "https://x.it/N2Ls?urn:a;196~art2"),
        # React-style heading ids start with ":"; they are still #fragments outside AKN.
        ("https://site/page", ":R1:", "html", "https://site/page#:R1:"),
        ("https://site/page#old", "new", "rst", "https://site/page#new"),
        ("https://site/page", "", "html", "https://site/page"),
    ],
)
def test_with_anchor(url, anchor, fmt, expected):
    assert ingestion._with_anchor(url, anchor, fmt) == expected


def test_resubmission_during_embedding_supersedes_the_running_worker(
    make_document, embedder, settings
):
    settings.EMBEDDING_CONCURRENCY = 1  # the embedder here touches the test's DB connection
    document = make_document(RIGHTS_DOC)

    def resubmit_mid_embedding(texts):
        _bump_generation(document)
        return embedder.embed_documents(texts)

    spy = _spy(embedder)
    spy.embed_documents.side_effect = resubmit_mid_embedding
    result = ingest_document(document.pk, embedder=spy, count_tokens=word_count)

    document.refresh_from_db()
    assert result.outcome is Outcome.SUPERSEDED
    assert Chunk.objects.count() == 0
    assert document.status == Document.Status.QUEUED


def test_task_for_an_older_generation_is_skipped(make_document, embedder):
    document = make_document(RIGHTS_DOC)
    Document.objects.filter(pk=document.pk).update(generation=2)
    assert ingest_document(document.pk, 1, embedder=embedder).outcome is Outcome.SKIPPED


def test_legacy_task_without_generation_still_ingests(make_document, embedder):
    document = make_document(RIGHTS_DOC)
    assert ingest_document(document.pk, None, embedder=embedder).outcome is Outcome.INGESTED


def test_failure_of_an_older_generation_does_not_touch_the_document(make_document):
    document = make_document(RIGHTS_DOC)
    Document.objects.filter(pk=document.pk).update(generation=2)
    import uuid

    ingestion.mark_failed(document.pk, 1, "boom", lease_owner=uuid.uuid4())
    ingestion.requeue(document.pk, 1, "retry", lease_owner=uuid.uuid4())
    document.refresh_from_db()
    assert (document.status, document.error) == (Document.Status.QUEUED, "")


def _bump_generation(document):
    Document.objects.filter(pk=document.pk).update(
        generation=F("generation") + 1, status=Document.Status.QUEUED
    )


def test_lease_is_renewed_after_each_embedding_batch(make_document, embedder, settings):
    settings.EMBEDDING_BATCH_SIZE = 1
    settings.CHUNK_MIN_TOKENS = 0
    document = make_document(RIGHTS_DOC)

    with mock.patch.object(ingestion, "renew_lease", wraps=ingestion.renew_lease) as renew:
        ingest_document(document.pk, embedder=embedder, count_tokens=word_count)

    # One check after loading, one per embedding batch, and one before publication.
    assert renew.call_count == Chunk.objects.count() + 2 == 4


def test_superseded_worker_stops_embedding_early(make_document, embedder, settings):
    settings.EMBEDDING_BATCH_SIZE = 1
    settings.EMBEDDING_CONCURRENCY = 1  # the embedder here touches the test's DB connection
    settings.CHUNK_MIN_TOKENS = 0
    document = make_document(RIGHTS_DOC)

    def resubmit_mid_embedding(texts):
        _bump_generation(document)
        return embedder.embed_documents(texts)

    spy = _spy(embedder)
    spy.embed_documents.side_effect = resubmit_mid_embedding
    result = ingest_document(document.pk, embedder=spy, count_tokens=word_count)

    assert result.outcome is Outcome.SUPERSEDED
    assert spy.embed_documents.call_count == 1


def test_superseded_unchanged_run_is_not_reported_unchanged(make_document, embedder):
    document = make_document(RIGHTS_DOC)
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)
    Document.objects.filter(pk=document.pk).update(status=Document.Status.QUEUED)
    real = ingestion.fingerprint

    def bump_then_fingerprint(*args, **kwargs):
        _bump_generation(document)
        return real(*args, **kwargs)

    with mock.patch.object(ingestion, "fingerprint", side_effect=bump_then_fingerprint):
        result = ingest_document(document.pk, embedder=embedder, count_tokens=word_count)

    assert result.outcome is Outcome.SUPERSEDED


def test_superseded_url_fetch_does_not_orphan_the_saved_file(embedder, settings):
    document = Document.objects.create(source_uri="https://example.com/page.md")

    def fetch_and_resubmit(*args, **kwargs):
        _bump_generation(document)
        return b"# Title\n\nbody", "text/markdown"

    with mock.patch.object(ingestion, "fetch_url", side_effect=fetch_and_resubmit):
        result = ingest_document(document.pk, embedder=embedder, count_tokens=word_count)

    assert result.outcome is Outcome.SUPERSEDED
    assert not [p for p in settings.MEDIA_ROOT.rglob("*") if p.is_file()]


def test_reclaimed_lease_invalidates_every_old_owner_write(make_document, embedder):
    document = make_document(RIGHTS_DOC)
    first = ingestion.claim(document.pk)
    assert first is not None
    Document.objects.filter(pk=document.pk).update(
        lease_expires_at=timezone.now() - timedelta(seconds=1)
    )
    second = ingestion.claim(document.pk)
    assert second is not None and second.owner != first.owner

    assert not ingestion.renew_lease(document.pk, first)
    ingestion.mark_failed(document.pk, 1, "old worker", lease_owner=first.owner)
    document.refresh_from_db()
    assert document.status == Document.Status.PROCESSING
    assert document.lease_owner == second.owner

    published = ingestion._ingest_claimed(
        document.pk, second, embedder, word_count, background_heartbeat=False
    )
    assert published.outcome is Outcome.INGESTED
    chunk_ids = list(Chunk.objects.values_list("id", flat=True))
    with pytest.raises(ingestion.Superseded):
        ingestion._ingest_claimed(
            document.pk, first, embedder, word_count, background_heartbeat=False
        )
    assert list(Chunk.objects.values_list("id", flat=True)) == chunk_ids


@pytest.mark.django_db(transaction=True, serialized_rollback=True)
def test_reclaimed_worker_cannot_publish_after_replacement_commits(make_document, embedder):
    document = make_document(RIGHTS_DOC)
    first = ingestion.claim(document.pk)
    assert first is not None
    old_embedded = threading.Event()
    release_old = threading.Event()
    old_errors: list[Exception] = []
    real_embed = ingestion._embed_all
    first_embed = True

    def pause_old_worker(*args, **kwargs):
        nonlocal first_embed
        vectors = real_embed(*args, **kwargs)
        if first_embed:
            first_embed = False
            old_embedded.set()
            assert release_old.wait(10)
        return vectors

    def stale_worker():
        try:
            with pytest.raises(ingestion.Superseded):
                ingestion._ingest_claimed(
                    document.pk, first, embedder, word_count, background_heartbeat=False
                )
        except Exception as exc:  # preserve thread failures for the main assertion
            old_errors.append(exc)
        finally:
            from django.db import close_old_connections

            close_old_connections()

    with (
        mock.patch.object(ingestion, "_embed_all", side_effect=pause_old_worker),
        # Simulate a worker that did not observe the lost heartbeat before its final DB fence.
        mock.patch.object(ingestion.LeaseHeartbeat, "check", return_value=None),
    ):
        thread = threading.Thread(target=stale_worker)
        thread.start()
        assert old_embedded.wait(10)
        Document.objects.filter(pk=document.pk).update(
            lease_expires_at=timezone.now() - timedelta(seconds=1)
        )
        second = ingestion.claim(document.pk)
        assert second is not None and second.owner != first.owner
        replacement = ingestion._ingest_claimed(
            document.pk, second, embedder, word_count, background_heartbeat=False
        )
        assert replacement.outcome is Outcome.INGESTED
        published_ids = list(Chunk.objects.values_list("id", flat=True))
        release_old.set()
        thread.join(10)

    assert not thread.is_alive()
    assert old_errors == []
    document.refresh_from_db()
    assert document.status == Document.Status.READY
    assert document.published_generation == second.generation
    assert list(Chunk.objects.values_list("id", flat=True)) == published_ids


def test_reconcile_requeues_stranded_documents_once(make_document):
    stale_queued = make_document(RIGHTS_DOC, uri="upload:a")
    abandoned = make_document(RIGHTS_DOC, uri="upload:b")
    make_document(RIGHTS_DOC, uri="upload:c")  # fresh: left alone
    old = timezone.now() - timedelta(hours=1)
    Document.objects.filter(pk=stale_queued.pk).update(updated_at=old)
    Document.objects.filter(pk=abandoned.pk).update(
        status=Document.Status.PROCESSING, updated_at=old
    )

    with mock.patch("documents.tasks.ingest_document.delay") as delay:
        assert reconcile_ingestion() == 2
    assert sorted(c.args for c in delay.call_args_list) == sorted(
        [(stale_queued.pk, 1), (abandoned.pk, 1)]
    )
    abandoned.refresh_from_db()
    assert abandoned.status == Document.Status.QUEUED
    with mock.patch("documents.tasks.ingest_document.delay"):
        assert reconcile_ingestion() == 0  # touched rows wait another window


def test_soft_time_limit_marks_the_document_failed(make_document):
    document = make_document(RIGHTS_DOC)

    def hit_limit(*args, on_claim, **kwargs):
        claimed = ingestion.claim(document.pk)
        assert claimed is not None
        on_claim(claimed)
        raise SoftTimeLimitExceeded()

    with mock.patch.object(ingestion, "ingest_document", side_effect=hit_limit):
        ingest_task.apply(args=(document.pk, 1))
    document.refresh_from_db()
    assert document.status == Document.Status.FAILED
    assert "time limit" in document.error


def test_old_file_survives_a_rolled_back_resubmission(make_document):
    document = make_document(RIGHTS_DOC)
    old = document.file.name
    with pytest.raises(RuntimeError), transaction.atomic():
        locked = Document.objects.select_for_update().get(pk=document.pk)
        resubmit(locked, new_file=("doc.md", ContentFile(b"# New\n\nText.")))
        raise RuntimeError
    with default_storage.open(old) as stored:
        assert stored.read() == RIGHTS_DOC.encode()


def test_old_file_is_deleted_once_the_resubmission_commits(
    make_document, django_capture_on_commit_callbacks
):
    document = make_document(RIGHTS_DOC)
    old = document.file.name
    with (
        mock.patch("documents.tasks.ingest_document.delay"),
        django_capture_on_commit_callbacks(execute=True),
        transaction.atomic(),
    ):
        resubmit(Document.objects.select_for_update().get(pk=document.pk), clear_file=True)
    assert not default_storage.exists(old)


@pytest.mark.parametrize(
    ("name", "content_type", "expected"),
    [
        ("https://x.com/doc.pdf?dl=1", "", "pdf"),
        ("https://x.com/download/123", "application/pdf", "pdf"),
        ("https://x.com/download/123", "", None),
        ("notes.MD", "", "markdown"),
    ],
)
def test_detect_format(name, content_type, expected):
    assert ingestion.detect_format(name, content_type) == expected


@pytest.mark.django_db
def test_extensionless_url_format_is_sniffed_at_fetch_time():
    document = Document.objects.create(source_uri="https://x.com/download/123", format="")
    claimed = ingestion.claim(document.pk)
    assert claimed is not None
    with mock.patch.object(ingestion, "fetch_url", return_value=(b"%PDF-1.4", "application/pdf")):
        ingestion._load_content(document, claimed)
    assert document.format == "pdf"


def test_changing_only_the_source_url_rebuilds_citation_links(make_document, embedder):
    document = make_document(RIGHTS_DOC)
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)
    Document.objects.filter(pk=document.pk).update(
        source_url="https://new.example/doc/", status=Document.Status.QUEUED
    )
    result = ingest_document(document.pk, embedder=embedder, count_tokens=word_count)
    assert result.outcome is Outcome.INGESTED
    urls = Chunk.objects.values_list("source_url", flat=True)
    assert all(u.startswith("https://new.example/doc/") for u in urls)


def test_failed_replacement_keeps_one_coherent_published_version(make_document, embedder):
    document = make_document("# Old law\n\nold text", uri="upload:versioned")
    document.title = "Old law"
    document.valid_as_of = date(2026, 1, 1)
    document.save()
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)
    document.refresh_from_db()
    model = f"{embedder.name}:{embedder.model}"
    collections = [document.collection_id]
    query = embedder.embed_query("old text")

    document.title = "New law"
    document.valid_as_of = date(2026, 2, 1)
    resubmit(document, new_file=("new.md", ContentFile(b"# New law\n\nnew text")))
    Document.objects.filter(pk=document.pk).update(status=Document.Status.FAILED)

    hits = vector_search(query, 1, embedding_model=model, collection_ids=collections)
    assert len(hits) == 1
    assert (hits[0].title, hits[0].text, hits[0].valid_as_of) == (
        "Old law",
        "old text",
        date(2026, 1, 1),
    )

    Document.objects.filter(pk=document.pk).update(status=Document.Status.QUEUED)
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)
    hits = vector_search(
        embedder.embed_query("new text"), 1, embedding_model=model, collection_ids=collections
    )
    assert (hits[0].title, hits[0].text, hits[0].valid_as_of) == (
        "New law",
        "new text",
        date(2026, 2, 1),
    )


def test_snapshot_backfill_does_not_label_ambiguous_failed_replacements(make_document, embedder):
    from importlib import import_module

    from django.apps import apps

    migration = import_module(
        "documents.migrations.0014_document_published_at_document_published_generation_and_more"
    )
    backfill_published_snapshots = migration.backfill_published_snapshots

    ready = make_document(RIGHTS_DOC)
    ambiguous = make_document(RIGHTS_DOC, uri="upload:ambiguous.md")
    for document in (ready, ambiguous):
        ingest_document(document.pk, embedder=embedder, count_tokens=word_count)
    Document.objects.update(
        published_generation=None,
        published_title="",
        published_valid_as_of=None,
        published_at=None,
    )
    Document.objects.filter(pk=ambiguous.pk).update(
        status=Document.Status.FAILED, title="Unpublished replacement"
    )

    backfill_published_snapshots(apps, None)

    ready.refresh_from_db()
    ambiguous.refresh_from_db()
    assert ready.published_generation == ready.generation
    assert ambiguous.published_generation is None


def test_fingerprint_depends_on_title_and_source_url(embedder):
    spec = ingestion.chunk_spec()
    base = ingestion.fingerprint(b"x", embedder, spec, title="a", source_url="u")
    assert base != ingestion.fingerprint(b"x", embedder, spec, title="b", source_url="u")
    assert base != ingestion.fingerprint(b"x", embedder, spec, title="a", source_url="v")


def test_reembed_stale_resubmits_documents_from_another_model(
    make_document, embedder, django_capture_on_commit_callbacks
):
    stale = make_document(RIGHTS_DOC)
    ingest_document(stale.pk, embedder=embedder, count_tokens=word_count)
    Chunk.objects.update(embedding_model="ollama:old-model")
    with (
        mock.patch("documents.tasks.ingest_document.delay") as delay,
        django_capture_on_commit_callbacks(execute=True),
    ):
        call_command("reembed_stale")
    stale.refresh_from_db()
    assert (stale.status, stale.generation) == (Document.Status.QUEUED, 2)
    delay.assert_called_once_with(stale.pk, 2)


def test_overlong_title_is_fingerprinted_truncated(make_document, embedder):
    document = make_document("# " + "T" * 700 + "\n\nbody text here.")

    first = ingest_document(document.pk, embedder=embedder, count_tokens=word_count)
    Document.objects.filter(pk=document.pk).update(status=Document.Status.QUEUED)
    second = ingest_document(document.pk, embedder=embedder, count_tokens=word_count)

    assert first.outcome is Outcome.INGESTED
    assert second.outcome is Outcome.UNCHANGED


def test_concurrent_embedding_preserves_order(settings, embedder):
    import random
    import time

    settings.EMBEDDING_BATCH_SIZE = 2
    settings.EMBEDDING_CONCURRENCY = 3

    def jittery(texts):
        time.sleep(random.random() / 50)
        return [[float(t)] for t in texts]

    renewed = []
    texts = [str(i) for i in range(11)]
    spy = _spy(embedder)
    spy.embed_documents.side_effect = jittery
    vectors = ingestion._embed_all(spy, texts, on_batch=lambda: renewed.append(1))

    assert vectors == [[float(i)] for i in range(11)]
    assert len(renewed) == 6  # once per completed batch


def test_failed_batch_cancels_the_rest_and_keeps_the_error_class(settings, embedder):
    settings.EMBEDDING_BATCH_SIZE = 1
    settings.EMBEDDING_CONCURRENCY = 2
    spy = _spy(embedder)
    spy.embed_documents.side_effect = ValueError("permanent")
    with pytest.raises(ValueError, match="permanent"):
        ingestion._embed_all(spy, [str(i) for i in range(50)])
    assert spy.embed_documents.call_count < 50


def _resubmit_content(document: Document, text: str) -> None:
    document.file.delete(save=False)
    document.file.save("doc.md", ContentFile(text.encode()), save=False)
    document.status = Document.Status.QUEUED
    document.save()


def _spy(embedder: EmbeddingProvider) -> mock.Mock:
    spy = mock.Mock(wraps=embedder)
    spy.name, spy.model, spy.dim = embedder.name, embedder.model, embedder.dim
    return spy


def _embedded(spy: mock.Mock) -> list[str]:
    return [text for call in spy.embed_documents.call_args_list for text in call.args[0]]


def test_reingest_embeds_only_changed_chunks(make_document, embedder, settings):
    settings.CHUNK_MIN_TOKENS = 0  # one chunk per section
    document = make_document(RIGHTS_DOC)
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)
    assert Chunk.objects.count() >= 2
    old = dict(Chunk.objects.values_list("heading_path", "embedding"))

    _resubmit_content(document, RIGHTS_DOC.replace("questo diritto.", "questo diritto al lavoro."))
    spy = _spy(embedder)
    ingest_document(document.pk, embedder=spy, count_tokens=word_count)

    embedded = _embedded(spy)
    assert len(embedded) == 1 and "diritto al lavoro." in embedded[0]
    new = dict(Chunk.objects.values_list("heading_path", "embedding"))
    assert new.keys() == old.keys()
    unchanged = next(h for h in new if h.endswith("Uguaglianza"))
    assert list(new[unchanged]) == list(old[unchanged])


def test_reuse_ignores_vectors_from_another_model(make_document, embedder, settings):
    settings.CHUNK_MIN_TOKENS = 0  # one chunk per section
    document = make_document(RIGHTS_DOC)
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)
    assert Chunk.objects.count() >= 2
    Chunk.objects.update(embedding_model="other:model")

    _resubmit_content(document, RIGHTS_DOC.replace("questo diritto.", "questo diritto al lavoro."))
    spy = _spy(embedder)
    ingest_document(document.pk, embedder=spy, count_tokens=word_count)

    assert len(_embedded(spy)) == Chunk.objects.count()


def test_reuse_keys_on_heading_too(make_document, embedder, settings):
    settings.CHUNK_MIN_TOKENS = 0  # one chunk per section
    document = make_document(RIGHTS_DOC)
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)
    assert Chunk.objects.count() >= 2

    _resubmit_content(document, RIGHTS_DOC.replace("## Lavoro", "## Diritto al lavoro"))
    spy = _spy(embedder)
    ingest_document(document.pk, embedder=spy, count_tokens=word_count)

    embedded = _embedded(spy)
    assert len(embedded) == 1 and "Diritto al lavoro" in embedded[0]


def test_reuse_never_pairs_a_new_title_with_an_old_vector(make_document, embedder, settings):
    settings.CHUNK_MIN_TOKENS = 0
    document = make_document(RIGHTS_DOC)
    ingest_document(document.pk, embedder=embedder, count_tokens=word_count)

    _resubmit_content(document, RIGHTS_DOC.replace("questo diritto.", "questo diritto al lavoro."))
    Document.objects.filter(pk=document.pk).update(title="Renamed")  # e.g. a curated title
    spy = _spy(embedder)
    ingest_document(document.pk, embedder=spy, count_tokens=word_count)

    assert len(_embedded(spy)) == Chunk.objects.count()  # the header changed for every chunk
