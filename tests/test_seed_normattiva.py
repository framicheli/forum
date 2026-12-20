import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import date, timedelta
from unittest import mock

import httpx
import pytest
from django.core.management import CommandError, call_command
from django.db import close_old_connections
from django.utils import timezone
from prometheus_client import REGISTRY

from accounts.models import AuditEvent
from documents import constitution
from documents.management.commands.seed_normattiva import CODES
from documents.models import Document
from documents.parsing import ParsedDocument, Section

from .test_akn import ARTICLES_XML, ATTACHMENTS_XML

pytestmark = pytest.mark.django_db

CC = "REGIO DECRETO_19420316_262"
PRIVACY = "DECRETO LEGISLATIVO_20030630_196"
OTHER = "DECRETO LEGISLATIVO_20990101_1"
OTHER_XML = ARTICLES_XML.replace("2003-06-30;196", "2099-01-01;1")
# A code abrogated as a whole: valid XML, no surviving article.
ABROGATED_XML = """<akomaNtoso xmlns="http://docs.oasis-open.org/legaldocml/ns/akn/3.0"><act>
<meta><identification><FRBRWork>
<FRBRalias name="urn:nir" value="urn:nir:stato:decreto.legislativo:2099-01-01;2"/>
</FRBRWork></identification></meta>
<body><article eId="art_1"><num>Art. 1.</num><paragraph><content>
<p>((PROVVEDIMENTO ABROGATO DAL D.LGS. 31 MARZO 2023, N. 36))</p>
</content></paragraph></article></body></act></akomaNtoso>"""


def make_zip(tmp_path, files: dict[str, str], name: str = "codici.zip"):
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as archive:
        for member, xml in files.items():
            if "/" in member:  # folder entries, like Normattiva's ZIP
                directory = member.rsplit("/", 1)[0] + "/"
                if directory not in archive.namelist():
                    archive.writestr(directory, "")
            archive.writestr(member, xml)
    return path


def default_zip(tmp_path, vigenza="2026-11-11"):
    return make_zip(
        tmp_path,
        {
            f"{CC}/1942-04-04_042U0262_VIGENZA_{vigenza}_V0.xml": ATTACHMENTS_XML,
            f"{PRIVACY}/2003-07-29_003G0218_VIGENZA_{vigenza}_V0.xml": ARTICLES_XML,
            f"{OTHER}/2099-01-02_099G0001_VIGENZA_{vigenza}_V0.xml": OTHER_XML,
        },
        name=f"codici-{vigenza}.zip",
    )


def full_zip(tmp_path, cc_xml=ATTACHMENTS_XML):
    files = {}
    for slug, (folder, title) in CODES.items():
        kind, stamp, num = folder.split("_")
        identity = f"{date.fromisoformat(stamp)};{num}"
        if slug == "cc":
            xml = cc_xml
        elif kind == "REGIO DECRETO":
            xml = ATTACHMENTS_XML.replace("1942-03-16;262", identity).replace(
                "CODICE CIVILE", title
            )
        else:
            xml = ARTICLES_XML.replace("2003-06-30;196", identity)
        files[f"{folder}/act_VIGENZA_2025-01-01_V0.xml"] = xml
    return make_zip(tmp_path, files, "complete.zip")


def seed(**options):
    out = io.StringIO()
    call_command("seed_normattiva", stdout=out, stderr=io.StringIO(), sync=True, **options)
    return out.getvalue()


@pytest.fixture
def reviewed_cost(settings, monkeypatch):
    doc = ParsedDocument(
        "Costituzione della Repubblica Italiana",
        [
            Section(["Principi fondamentali", "Art. 1"], "Repubblica.", "~art1", "1"),
            Section(["Principi fondamentali", "Art. 3"], "Dignità.", "~art3", "3"),
            Section(["Disposizioni transitorie e finali", "I"], "Stato.", ":1~art1"),
        ],
    )
    fetch = mock.Mock(return_value=(doc, {}))
    monkeypatch.setattr(constitution, "fetch_constitution", fetch)
    digest = hashlib.sha256(constitution.snapshot(doc, {})).hexdigest()
    settings.NORMATTIVA_CONSTITUTION_REVIEW = "2026-01-01:" + digest
    return fetch


def test_constitution_seed_is_idempotent(reviewed_cost, tmp_path):
    with mock.patch("documents.management.commands.seed_normattiva.Command._download") as download:
        assert "1 queued" in seed(codes="cost")
        doc = Document.objects.get(code="cost")
        assert doc.collection and doc.collection.slug == "codici"
        assert doc.status == Document.Status.READY
        assert doc.source_uri == "normattiva:urn:nir:stato:costituzione:1947-12-27"
        assert doc.published_valid_as_of == date(2026, 1, 1)
        assert doc.chunks.count() == 3
        assert doc.chunks.get(article="3").source_url.endswith("1947-12-27~art3")
        assert doc.chunks.get(article="").source_url.endswith("1947-12-27:1~art1")
        assert "1 unchanged" in seed(codes="cost", refresh=True)
        download.assert_not_called()
    assert reviewed_cost.call_count == 2
    seed(zip=full_zip(tmp_path))
    assert reviewed_cost.call_count == 2
    assert Document.objects.get(pk=doc.pk).generation == doc.generation


def test_constitution_review_guards_publication(reviewed_cost):
    seed(codes="cost")
    doc = Document.objects.get(code="cost")
    reviewed_cost.return_value[1]["~art3"] = ["Updated applicability note"]
    with pytest.raises(CommandError, match="review"):
        seed(codes="cost")
    doc.refresh_from_db()
    assert doc.generation == doc.published_generation == 1
    assert doc.chunks.count() == 3


def test_constitution_selection(reviewed_cost, tmp_path):
    archive = full_zip(tmp_path)
    with mock.patch(
        "documents.management.commands.seed_normattiva.Command._download",
        return_value=nullcontext(archive),
    ):
        seed(codes="cc")
        seed(all=True)
        with pytest.raises(CommandError, match="--zip"):
            seed(codes="cost", zip=archive)
        reviewed_cost.assert_not_called()
        seed(refresh=True)
        reviewed_cost.assert_called_once()
        assert Document.objects.get(code="cost").status == Document.Status.READY


def test_cost_fetch_failure_does_not_strand_zip_ingestion(reviewed_cost, tmp_path):
    reviewed_cost.side_effect = httpx.ReadTimeout("network unavailable")
    with (
        mock.patch(
            "documents.management.commands.seed_normattiva.Command._download",
            return_value=nullcontext(default_zip(tmp_path)),
        ),
        pytest.raises(CommandError, match="network unavailable"),
    ):
        seed(codes="cost,cc")
    assert Document.objects.get().status == Document.Status.READY
    assert Document.objects.get().code == "cc"


def test_other_collection_is_scoped_and_zip_cannot_replace_cost(reviewed_cost, tmp_path):
    seed(codes="cost", collection="uploads")
    doc = Document.objects.get(collection__slug="uploads", code="cost")
    assert not Document.objects.filter(collection__slug="codici").exists()
    conflicting = ARTICLES_XML.replace(
        "urn:nir:stato:decreto.legislativo:2003-06-30;196", constitution.URN
    )
    archive = make_zip(tmp_path, {f"{OTHER}/act.xml": conflicting})
    seed(zip=archive, all=True, collection="uploads")
    doc.refresh_from_db()
    assert doc.generation == 1 and doc.format == Document.Format.CONSTITUTION


def test_constitution_without_review_is_not_fetched(settings):
    settings.NORMATTIVA_CONSTITUTION_REVIEW = ""
    with mock.patch.object(constitution, "fetch_constitution") as fetch:
        with pytest.raises(CommandError, match="review"):
            seed(codes="cost")
        fetch.assert_not_called()


def test_seeds_curated_codes_only_by_default(tmp_path):
    output = seed(zip=full_zip(tmp_path))

    assert "7 queued, 0 unchanged" in output
    cc = Document.objects.get(source_uri="normattiva:urn:nir:stato:regio.decreto:1942-03-16;262")
    assert cc.title == "Codice civile"
    assert cc.format == Document.Format.AKN
    assert cc.status == Document.Status.READY
    assert cc.source_url == (
        "https://www.normattiva.it/uri-res/N2Ls?urn:nir:stato:regio.decreto:1942-03-16;262"
    )
    assert cc.chunks.filter(source_url__endswith=";262:2~art1453").exists()
    assert set(Document.objects.values_list("code", flat=True)) == set(CODES)


def test_vigenza_date_is_stored(tmp_path):
    seed(zip=default_zip(tmp_path, vigenza="2026-11-11"), codes="cc,privacy")
    assert set(Document.objects.values_list("valid_as_of", flat=True)) == {date(2026, 11, 11)}


def test_vigenza_parses_dashed_and_compact_names():
    from documents.management.commands.seed_normattiva import _vigenza

    assert _vigenza("X/a_VIGENZA_2026-11-20_V0.xml") == date(2026, 11, 20)
    assert _vigenza("X/a_VIGENZA_20261120_V0.xml") == date(2026, 11, 20)
    assert _vigenza("X/a_VIGENZA_2026-13-45_V0.xml") is None
    assert _vigenza("X/a.xml") is None


def test_codes_option_filters_and_rejects_unknown(tmp_path):
    archive = default_zip(tmp_path)
    seed(zip=archive, codes="cc")
    assert Document.objects.count() == 1
    with pytest.raises(CommandError, match="nope"):
        seed(zip=archive, codes="cc,nope")


def test_reseed_with_renamed_file_updates_same_document(tmp_path):
    seed(zip=default_zip(tmp_path, vigenza="2026-11-11"), codes="cc,privacy")
    output = seed(zip=default_zip(tmp_path, vigenza="2026-12-01"), codes="cc,privacy")

    # the in-force date is part of the fingerprint: a new date re-queues, never duplicates
    assert "2 queued, 0 unchanged" in output
    assert Document.objects.count() == 2
    assert set(Document.objects.values_list("valid_as_of", flat=True)) == {date(2026, 12, 1)}


def test_unchanged_codes_are_not_reparsed(tmp_path):
    archive = default_zip(tmp_path)
    seed(zip=archive, codes="cc,privacy")
    with mock.patch("documents.management.commands.seed_normattiva.parse") as parse:
        output = seed(zip=archive, codes="cc,privacy")

    assert "0 queued, 2 unchanged" in output
    parse.assert_not_called()


def test_changed_text_requeues_the_same_document(tmp_path):
    seed(zip=default_zip(tmp_path), codes="cc,privacy")
    changed = make_zip(
        tmp_path, {f"{CC}/new_VIGENZA_2026-12-01_V0.xml": ATTACHMENTS_XML.replace("bis.", "ter.")}
    )
    output = seed(zip=changed, codes="cc")

    assert "1 queued" in output
    assert Document.objects.filter(title="Codice civile").count() == 1


def test_all_includes_uncurated_folders_and_skips_empty_codes(tmp_path):
    archive = make_zip(
        tmp_path,
        {
            f"{CC}/a_VIGENZA_2025-01-01_V0.xml": ATTACHMENTS_XML,
            f"{OTHER}/b.xml": OTHER_XML,
            "DECRETO LEGISLATIVO_20990101_2/c.xml": ABROGATED_XML,
        },
    )
    output = seed(zip=archive, all=True)

    assert "2 queued, 0 unchanged, 1 skipped" in output
    other = Document.objects.get(
        source_uri="normattiva:urn:nir:stato:decreto.legislativo:2099-01-01;1"
    )
    assert other.title == "Codice di prova."  # parsed title for codes outside the curated list
    assert other.status == Document.Status.READY


def test_requeued_uncurated_code_keeps_its_title(tmp_path):
    archive = make_zip(tmp_path, {f"{OTHER}/b.xml": OTHER_XML})
    seed(zip=archive, all=True)
    other = Document.objects.get()
    assert other.title == "Codice di prova."
    # A later transient failure leaves it FAILED with an unchanged fingerprint; re-seeding
    # requeues it, and ingestion takes the "unchanged" path, which never re-derives the title.
    Document.objects.filter(pk=other.pk).update(status=Document.Status.FAILED)
    seed(zip=archive, all=True)
    other.refresh_from_db()
    assert (other.title, other.status) == ("Codice di prova.", Document.Status.READY)


def test_confirmed_abrogation_withdraws_the_old_published_version(tmp_path):
    seed(zip=make_zip(tmp_path, {f"{OTHER}/old.xml": OTHER_XML}), all=True)
    document = Document.objects.get()
    assert document.status == Document.Status.READY
    assert document.chunks.exists()

    abrogated = ABROGATED_XML.replace("2099-01-01;2", "2099-01-01;1")
    output = seed(zip=make_zip(tmp_path, {f"{OTHER}/new.xml": abrogated}), all=True)

    document.refresh_from_db()
    assert "1 withdrawn" in output
    assert document.status == Document.Status.WITHDRAWN
    assert document.published_generation is None
    assert not document.chunks.exists()

    output = seed(zip=make_zip(tmp_path, {f"{OTHER}/new.xml": abrogated}), all=True)
    document.refresh_from_db()
    assert "0 queued, 1 unchanged" in output
    assert document.generation == 2  # the confirmed withdrawal is idempotent
    assert AuditEvent.objects.filter(action="document.withdraw").count() == 1
    with pytest.raises(CommandError):
        seed(zip=make_zip(tmp_path, {f"{OTHER}/old.xml": OTHER_XML}), all=True)
    assert not document.chunks.exists()


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "duplicate",
        "empty",
        "xml",
        "identity",
        "unrecognized",
        "older",
        "future",
        "undated",
    ],
)
def test_incomplete_export_preserves_published_snapshot(tmp_path, bad):
    seed(zip=default_zip(tmp_path), codes="cc,privacy")
    before = list(Document.objects.order_by("pk").values())
    files = {f"{PRIVACY}/act_VIGENZA_2026-12-01_V0.xml": ARTICLES_XML}
    stamp = {"older": "2025-01-01", "future": "2999-01-01", "undated": "bad"}.get(bad, "2026-12-01")
    if bad != "missing":
        files[f"{CC}/act_VIGENZA_{stamp}_V0.xml"] = {
            "empty": "",
            "xml": "<bad",
            "identity": ARTICLES_XML,
            "unrecognized": ATTACHMENTS_XML.replace("attachment", "unknown").replace(
                "article", "unknown"
            ),
        }.get(bad, ATTACHMENTS_XML)
    if bad == "duplicate":
        files[f"{CC}/second.xml"] = ATTACHMENTS_XML
    with pytest.raises(CommandError):
        seed(zip=make_zip(tmp_path, files), codes="cc,privacy")
    assert list(Document.objects.order_by("pk").values()) == before
    assert all(doc.chunks.exists() for doc in Document.objects.all())
    assert not AuditEvent.objects.filter(action="document.withdraw").exists()


def test_all_ignores_unpublished_empty_extras_but_not_missing_published_codes(tmp_path):
    empty = OTHER_XML.replace("article", "unsupported")
    output = seed(zip=make_zip(tmp_path, {f"{OTHER}/empty.xml": empty}), all=True)
    assert "1 skipped" in output
    seed(zip=default_zip(tmp_path), codes="cc")
    with pytest.raises(CommandError, match="Incomplete"):
        seed(zip=make_zip(tmp_path, {}), all=True)
    assert Document.objects.get().status == Document.Status.READY


def test_multiple_explicit_repeals_need_review(tmp_path):
    seed(zip=default_zip(tmp_path), codes="cc,privacy")
    files = {}
    for folder, urn in [
        (CC, "regio.decreto:1942-03-16;262"),
        (PRIVACY, "decreto.legislativo:2003-06-30;196"),
    ]:
        files[f"{folder}/act_VIGENZA_2026-12-01_V0.xml"] = ABROGATED_XML.replace(
            "decreto.legislativo:2099-01-01;2", urn
        )
    with pytest.raises(CommandError, match="Multiple withdrawals"):
        seed(zip=make_zip(tmp_path, files), codes="cc,privacy")
    assert Document.objects.filter(status="ready", generation=1).count() == 2


def test_same_date_correction_replaces_only_the_selected_code(tmp_path):
    seed(zip=default_zip(tmp_path), codes="cc,privacy")
    changed = ARTICLES_XML.replace("Si applica ((anche)) ai dati pubblici.", "Nuovo testo.")
    archive = make_zip(tmp_path, {f"{PRIVACY}/act_VIGENZA_2026-11-11_V0.xml": changed})
    seed(zip=archive, codes="privacy")
    doc = Document.objects.get(code="privacy")
    assert (
        doc.published_generation == 2 and doc.chunks.filter(text__contains="Nuovo testo.").exists()
    )
    assert not doc.chunks.filter(text__contains="dati pubblici").exists()
    assert Document.objects.get(code="cc").generation == 1


@pytest.mark.parametrize("published", [False, True])
def test_decree_without_code_attachments_cannot_pass_live_check(tmp_path, settings, published):
    settings.CORPUS_DIR = tmp_path
    cache = tmp_path / "normattiva-codici-vigente.zip"
    if published:
        original = full_zip(tmp_path).read_bytes()
        cache.write_bytes(original)
        seed()
    before = list(Document.objects.order_by("pk").values())
    decree = ATTACHMENTS_XML.split("<attachments>")[0] + "</act></akomaNtoso>"
    partial = full_zip(tmp_path, decree).read_bytes()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=partial))
    real_client = httpx.Client
    with (
        mock.patch("httpx.Client", lambda **kw: real_client(transport=transport, **kw)),
        pytest.raises(CommandError, match="Incomplete"),
    ):
        seed(refresh=True)
    assert list(Document.objects.order_by("pk").values()) == before
    assert REGISTRY.get_sample_value("rag_normattiva_last_attempt_success") == 0
    assert REGISTRY.get_sample_value("rag_normattiva_last_check_timestamp_seconds") == 0
    if published:
        assert Document.objects.get(code="cc").chunks.filter(article="1453").exists()
        assert cache.read_bytes() == original
    else:
        assert not cache.exists()


def test_missing_article_needs_explicit_repeal_even_when_count_is_unchanged(tmp_path):
    seed(zip=default_zip(tmp_path), codes="privacy")
    member = f"{PRIVACY}/act_VIGENZA_2026-12-01_V0.xml"
    changed = ARTICLES_XML.replace("2-quinquies", "2-sexies")
    with pytest.raises(CommandError, match="2quinquies"):
        seed(zip=make_zip(tmp_path, {member: changed}), codes="privacy")
    doc = Document.objects.get(code="privacy")
    assert doc.published_generation == 1 and doc.chunks.filter(article="2quinquies").exists()
    repealed = changed.replace("art_3", "art_2-quinquies").replace("Art. 3.", "Art. 2-quinquies.")
    seed(zip=make_zip(tmp_path, {member: repealed}), codes="privacy")
    assert set(doc.chunks.values_list("article", flat=True)) == {"1", "2sexies"}


def test_mass_loss_does_not_replace_cache(tmp_path, settings):
    settings.CORPUS_DIR = tmp_path
    cache = tmp_path / "normattiva-codici-vigente.zip"
    original = full_zip(tmp_path).read_bytes()
    cache.write_bytes(original)
    seed()
    partial = default_zip(tmp_path).read_bytes()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=partial))
    real_client = httpx.Client
    with (
        mock.patch("httpx.Client", lambda **kw: real_client(transport=transport, **kw)),
        pytest.raises(CommandError),
    ):
        seed(refresh=True)
    assert cache.read_bytes() == original
    assert Document.objects.filter(status="ready", generation=1).count() == 7
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.django_db(transaction=True, serialized_rollback=True)
def test_concurrent_seeds_create_one_generation(tmp_path):
    archive = default_zip(tmp_path)

    def run_seed():
        try:
            call_command(
                "seed_normattiva",
                zip=archive,
                codes="cc",
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
        finally:
            close_old_connections()

    with (
        mock.patch("documents.services.publish_ingestion"),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        futures = [pool.submit(run_seed) for _ in range(2)]
        for future in futures:
            future.result()

    documents = list(Document.objects.all())
    assert len(documents) == 1
    assert documents[0].generation == 1


def test_oversized_member_rejects_managed_export(tmp_path, settings):
    settings.INGEST_MAX_FILE_BYTES = 100
    with pytest.raises(CommandError):
        seed(zip=default_zip(tmp_path), codes="cc,privacy")
    assert Document.objects.count() == 0


def test_members_outside_a_code_folder_are_ignored(tmp_path):
    archive = make_zip(tmp_path, {f"../{CC}/evil.xml": ATTACHMENTS_XML, "loose.xml": ARTICLES_XML})
    seed(zip=archive, all=True)
    assert Document.objects.count() == 0


def test_sync_ingest_failure_fails_the_command(tmp_path):
    # A swallowed embed timeout once left a code out of the CI corpus and the eval blamed retrieval.
    with (
        mock.patch(
            "documents.ingestion.ingest_document", side_effect=RuntimeError("ollama: ReadTimeout")
        ),
        pytest.raises(CommandError, match="2 document"),
    ):
        seed(zip=default_zip(tmp_path), codes="cc,privacy")


def test_live_check_is_not_the_same_as_publication(tmp_path, settings):
    settings.NORMATTIVA_CONSTITUTION_REVIEW = ""
    archive = full_zip(tmp_path)

    def metric(name, **labels):
        return REGISTRY.get_sample_value("rag_normattiva_" + name, labels)

    assert metric("last_check_timestamp_seconds") == 0
    assert metric("current", code="cc") == 0
    with mock.patch(
        "documents.management.commands.seed_normattiva.Command._download",
        side_effect=lambda **kw: nullcontext(archive),
    ):
        seed()
        seed(codes="cc", refresh=True)
        seed(zip=archive, refresh=True)
        assert metric("last_check_timestamp_seconds") == 0
        seed(refresh=True)
        last = metric("last_check_timestamp_seconds")
        assert last and last > 0
        assert metric("last_attempt_success") == 1
        assert metric("current", code="cc") == 1
        doc = Document.objects.get(code="cc")
        assert doc.published_at is not None
        assert metric("published_timestamp_seconds", code="cc") == doc.published_at.timestamp()
        with mock.patch(
            "django.utils.timezone.now", return_value=timezone.now() + timedelta(days=1)
        ):
            seed(refresh=True)
        assert metric("last_check_timestamp_seconds") > last
        assert metric("published_timestamp_seconds", code="cc") == doc.published_at.timestamp()
        doc.refresh_from_db()
        assert doc.published_valid_as_of == date(2025, 1, 1)
        Document.objects.filter(pk=doc.pk).update(status=Document.Status.PROCESSING)
        assert metric("current", code="cc") == 0
        Document.objects.filter(pk=doc.pk).update(
            status=Document.Status.READY, ingested_fingerprint="different"
        )
        assert metric("current", code="cc") == 0
        assert metric("current", code="privacy") == 1


def test_failed_refresh_does_not_clear_staleness(tmp_path, reviewed_cost):
    archive = full_zip(tmp_path)
    with mock.patch(
        "documents.management.commands.seed_normattiva.Command._download",
        side_effect=lambda **kw: nullcontext(archive),
    ):
        seed(refresh=True)
        checked = REGISTRY.get_sample_value("rag_normattiva_last_check_timestamp_seconds")
        assert (
            checked and REGISTRY.get_sample_value("rag_normattiva_current", {"code": "cost"}) == 1
        )
        reviewed_cost.side_effect = httpx.ReadTimeout("unavailable")
        with pytest.raises(CommandError):
            seed(refresh=True)
        seed(codes="cc", refresh=True)
        assert REGISTRY.get_sample_value("rag_normattiva_last_attempt_success") == 0
        assert REGISTRY.get_sample_value("rag_normattiva_last_check_timestamp_seconds") == checked
        reviewed_cost.side_effect = None
        seed(refresh=True)
        assert REGISTRY.get_sample_value("rag_normattiva_last_attempt_success") == 1


def test_download_retries_a_failed_file_link(tmp_path, settings):
    settings.CORPUS_DIR = tmp_path / "corpus"
    archive = full_zip(tmp_path).read_bytes()
    replies = iter([httpx.Response(400), httpx.Response(200, content=archive)])
    transport = httpx.MockTransport(lambda request: next(replies))
    real_client = httpx.Client
    module = "documents.management.commands.seed_normattiva"
    with (
        mock.patch(f"{module}.httpx.Client", lambda **kw: real_client(transport=transport, **kw)),
        mock.patch(f"{module}.time.sleep"),
    ):
        output = seed()
    assert "7 queued" in output
    assert (settings.CORPUS_DIR / "normattiva-codici-vigente.zip").read_bytes() == archive
