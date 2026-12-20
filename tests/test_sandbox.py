from __future__ import annotations

from unittest import mock

import pytest

from documents import ingestion
from documents.models import Document
from documents.parsing import ParsedDocument, ParseError, Section, parse
from documents.sandbox import parse_document

from .test_akn import ARTICLES_XML


def test_isolated_parser_returns_a_document(settings):
    settings.INGEST_PARSE_ISOLATION = True
    settings.INGEST_PARSE_TIMEOUT_SECONDS = 10
    settings.INGEST_PARSE_MEMORY_MB = 512
    parsed = parse_document(b"# Title\n\nbody text", "markdown")
    assert parsed.title == "Title"
    assert [s.text for s in parsed.sections] == ["body text"]


def test_isolated_parser_preserves_article_metadata(settings):
    settings.INGEST_PARSE_ISOLATION = True
    content = ARTICLES_XML.encode()
    assert parse_document(content, "akn") == parse(content, "akn")


def test_isolated_parser_works_from_a_daemonic_celery_child(settings):
    import multiprocessing

    settings.INGEST_PARSE_ISOLATION = True
    current = multiprocessing.current_process()
    previous = current.daemon
    current.daemon = True
    try:
        assert parse_document(b"plain text", "text").sections[0].text == "plain text"
    finally:
        current.daemon = previous


def test_isolated_parser_is_killed_at_the_deadline(settings):
    settings.INGEST_PARSE_ISOLATION = True
    settings.INGEST_PARSE_TIMEOUT_SECONDS = 0  # force expiry even during interpreter startup
    with pytest.raises(ParseError, match="time/resource limit"):
        parse_document(b"# Title\n\nbody text", "markdown")


def test_extracted_text_limit_applies_without_isolation(settings):
    settings.INGEST_PARSE_ISOLATION = False
    settings.INGEST_MAX_EXTRACTED_CHARS = 3
    with pytest.raises(ParseError, match="too much text"):
        parse_document(b"too long", "text")


def test_pdf_page_limit_is_enforced_before_extracting_pages():
    reader = mock.Mock()
    reader.pages = [mock.Mock(), mock.Mock()]
    with (
        mock.patch("pypdf.PdfReader", return_value=reader),
        pytest.raises(ParseError, match="more than 1 pages"),
    ):
        parse(b"pdf", "pdf", max_pdf_pages=1)
    reader.pages[0].extract_text.assert_not_called()


def test_section_and_chunk_limits_fail_before_embedding(
    make_document, embedder, settings, monkeypatch
):
    settings.INGEST_MAX_SECTIONS_PER_DOCUMENT = 1
    settings.INGEST_MAX_CHUNKS_PER_DOCUMENT = 1
    document = make_document("a\n\nb")
    parsed = ParsedDocument("Title", [Section([], "a"), Section([], "b")])
    monkeypatch.setattr(ingestion, "parse_document", lambda *args, **kwargs: parsed)
    with pytest.raises(ParseError, match="too many sections"):
        ingestion.ingest_document(document.pk, embedder=embedder)

    settings.INGEST_MAX_SECTIONS_PER_DOCUMENT = 10
    monkeypatch.setattr(
        ingestion,
        "chunk_sections",
        lambda *args, **kwargs: [mock.Mock(), mock.Mock()],
    )
    Document.objects.filter(pk=document.pk).update(
        status=Document.Status.QUEUED, lease_owner=None, lease_expires_at=None
    )
    with pytest.raises(ParseError, match="too many chunks"):
        ingestion.ingest_document(document.pk, embedder=embedder)
