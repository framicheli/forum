from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from unittest import mock

import pytest
from django.core.cache import cache
from django.core.files.base import ContentFile

import providers
from accounts.models import ApiKey, hash_key
from documents.chunking import default_token_counter
from documents.models import Collection, Document
from providers.fake import FakeEmbeddings
from query.service import get_query_graph


@pytest.fixture
def redis_up():
    """Stub the /readyz Redis probe so readiness tests don't need a live Redis (CI has none)."""
    with mock.patch("config.health.redis.Redis.from_url") as from_url:
        yield from_url.return_value.__enter__.return_value


def word_count(text: str) -> int:
    """Deterministic stand-in for a tokenizer."""
    return len(text.split())


@pytest.fixture(autouse=True)
def _test_settings(settings, tmp_path) -> Iterator[None]:
    settings.LLM_PROVIDER = "fake"
    settings.EMBEDDING_PROVIDER = "fake"
    settings.MEDIA_ROOT = tmp_path / "media"
    settings.ALLOWED_HOSTS = ["testserver"]
    settings.SECURE_SSL_REDIRECT = False  # tests use plain-HTTP clients
    settings.INGEST_PARSE_ISOLATION = False  # dedicated sandbox tests enable the subprocess
    # FakeEmbeddings scores are low and shift with EMBEDDING_DIM (bucket collisions).
    settings.RAG_MIN_SCORE = 0.1
    settings.RAG_REQUIRE_API_KEY = False
    cache.clear()
    for cached in (
        providers.get_chat_provider,
        providers.get_embedding_provider,
        providers.get_rerank_provider,
        get_query_graph,
        default_token_counter,
    ):
        cached.cache_clear()
    yield


@pytest.fixture
def embedder(settings) -> FakeEmbeddings:
    return FakeEmbeddings(dim=settings.EMBEDDING_DIM)


@pytest.fixture
def make_document(db, collections) -> Callable[..., Document]:
    def factory(
        content: str | bytes,
        *,
        fmt: str = "markdown",
        uri: str = "upload:doc.md",
        source_url: str = "https://example.com/doc/",
        collection: str = "uploads",
    ) -> Document:
        raw = content.encode() if isinstance(content, str) else content
        document = Document(
            source_uri=uri,
            format=fmt,
            source_url=source_url,
            collection=collections[collection],
        )
        document.file.save(
            "doc." + ("md" if fmt == "markdown" else fmt), ContentFile(raw), save=False
        )
        document.save()
        return document

    return factory


RIGHTS_DOC = """# Costituzione

## Uguaglianza

Tutti i cittadini hanno pari dignità sociale e sono eguali davanti alla legge,
senza distinzione di sesso, di razza, di lingua o di religione.

## Lavoro

La Repubblica riconosce a tutti i cittadini il diritto al lavoro e promuove le
condizioni che rendano effettivo questo diritto.
"""

CONTRACT_DOC = """# Contratti

## risoluzione

La risoluzione per inadempimento del contratto può essere chiesta dalla parte che
ha subito un inadempimento di non scarsa importanza.

## recesso

Il recesso unilaterale può essere esercitato finché il contratto non abbia avuto
un principio di esecuzione, salvo patto contrario.
"""


@pytest.fixture
def collections(db) -> dict[str, Collection]:
    """Default collections plus a second public collection for isolation tests."""
    spec = {
        "codici": ("italian", True),
        "commentari": ("italian", True),
        "uploads": ("english", False),
    }
    return {
        slug: Collection.objects.get_or_create(
            slug=slug, defaults={"name": slug, "language": lang, "public": public}
        )[0]
        for slug, (lang, public) in spec.items()
    }


@pytest.fixture
def make_api_key(db, collections) -> Callable[..., ApiKey]:
    """An ApiKey row for plaintext `key` with read/write grants given as collection slugs."""

    def factory(key: str, *, read: Iterable[str] = (), write: Iterable[str] = ()) -> ApiKey:
        api_key = ApiKey.objects.create(name=f"test-{key}", prefix=key[:8], key_hash=hash_key(key))
        api_key.read_collections.set([collections[s] for s in read])
        api_key.write_collections.set([collections[s] for s in write])
        return api_key

    return factory
