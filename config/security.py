from django.core.exceptions import ImproperlyConfigured

INSECURE_SECRET_KEY = "dev-insecure"  # noqa: S105 - sentinel rejected by production WSGI


def check_secret_key(*, debug: bool, secret_key: str) -> None:
    if not debug and secret_key == INSECURE_SECRET_KEY:
        raise ImproperlyConfigured(
            "DJANGO_SECRET_KEY must be set to a unique value when DJANGO_DEBUG is off"
        )


def check_anonymous_access(*, debug: bool, require_api_key: bool, allow_anonymous: bool) -> None:
    if not debug and not require_api_key and not allow_anonymous:
        raise ImproperlyConfigured(
            "RAG_REQUIRE_API_KEY=false with DJANGO_DEBUG off would let anyone read every "
            "collection; set RAG_ALLOW_ANONYMOUS=true if that is really intended"
        )


def check_candidates(*, candidates: int, ef_search: int) -> None:
    if ef_search < candidates:
        raise ImproperlyConfigured(
            f"RAG_HNSW_EF_SEARCH ({ef_search}) must be at least RAG_CANDIDATES ({candidates}): "
            "HNSW returns at most ef_search rows, silently capping the vector leg"
        )


TEI_MAX_CLIENT_BATCH = 128
MAX_PINNED = 10


def check_rerank_batch(*, provider: str, candidates: int, text_candidates: int) -> None:
    if provider == "tei" and candidates + text_candidates + MAX_PINNED > TEI_MAX_CLIENT_BATCH:
        raise ImproperlyConfigured(
            f"RAG_CANDIDATES ({candidates}) + RAG_TEXT_RERANK_CANDIDATES ({text_candidates}) + "
            f"{MAX_PINNED} pinned chunks exceeds TEI's "
            f"--max-client-batch-size ({TEI_MAX_CLIENT_BATCH}): every rerank would be rejected. "
            "Lower RAG_CANDIDATES/RAG_TEXT_RERANK_CANDIDATES or raise the flag in "
            "docker-compose.yml and here"
        )


def default_generation_deadline(provider: str) -> int:
    return 600 if provider == "ollama" else 120


def check_generation_deadline(seconds: int) -> None:
    if seconds <= 0:
        raise ImproperlyConfigured(f"RAG_GENERATION_DEADLINE_SECONDS must be > 0, got {seconds}")


def check_fallback(*, provider: str, model: str) -> None:
    if bool(provider) != bool(model):
        raise ImproperlyConfigured(
            "LLM_FALLBACK_PROVIDER and LLM_FALLBACK_MODEL must be set together (or both empty)"
        )
