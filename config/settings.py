"""Django settings"""

from pathlib import Path

import environ
from celery.schedules import crontab
from django.core.exceptions import ImproperlyConfigured

from config.security import (
    INSECURE_SECRET_KEY,
    check_candidates,
    check_fallback,
    check_generation_deadline,
    check_rerank_batch,
    default_generation_deadline,
)

BASE_DIR = Path(__file__).resolve().parent.parent

env = environ.Env()
environ.Env.read_env(BASE_DIR / ".env", overwrite=False)

# --- Core -------------------------------------------------------------------

SECRET_KEY = env("DJANGO_SECRET_KEY", default=INSECURE_SECRET_KEY)
DEBUG = env.bool("DJANGO_DEBUG", default=False)
ALLOWED_HOSTS = env.list("DJANGO_ALLOWED_HOSTS", default=["localhost", "127.0.0.1", "web"])
if DOMAIN := env("DOMAIN", default=""):
    ALLOWED_HOSTS = [*ALLOWED_HOSTS, DOMAIN]
if not DEBUG:
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
    SECURE_SSL_REDIRECT = env.bool("DJANGO_SECURE_SSL_REDIRECT", default=True)
    SECURE_HSTS_SECONDS = 31536000
    SESSION_COOKIE_SECURE = CSRF_COOKIE_SECURE = True
    USE_X_FORWARDED_HOST = False
    SECURE_REDIRECT_EXEMPT = [r"^healthz$", r"^readyz$", r"^metrics$"]
    SILENCED_SYSTEM_CHECKS = ["security.W003", "security.W005", "security.W021"]

INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "django.contrib.staticfiles",
    "django.contrib.postgres",
    "rest_framework",
    "accounts",
    "documents",
    "query",
]

MIDDLEWARE = [
    "config.middleware.RequestIdMiddleware",
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "config.middleware.MaxBodySizeMiddleware",
    "config.middleware.DatabaseUnavailableMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.middleware.common.CommonMiddleware",
]

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {"context_processors": ["django.template.context_processors.request"]},
    }
]

DATABASES = {"default": env.db("DATABASE_URL", default="postgres://rag:rag@localhost:5432/rag")}
if env.bool("DB_POOL", default=True):
    DATABASES["default"]["CONN_MAX_AGE"] = 0
    DATABASES["default"].setdefault("OPTIONS", {})["pool"] = {
        "min_size": 2,
        "max_size": env.int("DB_POOL_MAX", default=10),
        "timeout": env.float("DB_POOL_TIMEOUT", default=10),
    }
else:
    DATABASES["default"]["CONN_MAX_AGE"] = env.int("DB_CONN_MAX_AGE", default=60)
DATABASES["default"]["CONN_HEALTH_CHECKS"] = True

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
USE_TZ = True
TIME_ZONE = "UTC"
LANGUAGE_CODE = "en-us"

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "var" / "static"
MEDIA_ROOT = Path(env("MEDIA_ROOT", default=str(BASE_DIR / "var" / "media")))
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "whitenoise.storage.CompressedManifestStaticFilesStorage"},
}

DATA_UPLOAD_MAX_MEMORY_SIZE = 2 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 2 * 1024 * 1024

# --- REST framework ---

RAG_REQUIRE_API_KEY = env.bool("RAG_REQUIRE_API_KEY", default=True)
RAG_ALLOW_ANONYMOUS = env.bool("RAG_ALLOW_ANONYMOUS", default=False)

_cache_url = env("CACHE_URL", default="")
CACHES = {
    "default": {"BACKEND": "django.core.cache.backends.redis.RedisCache", "LOCATION": _cache_url}
    if _cache_url
    else {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}
}

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": ["config.auth.ApiKeyAuthentication"],
    "DEFAULT_PERMISSION_CLASSES": ["config.auth.ApiKeyRequired"],
    "DEFAULT_THROTTLE_CLASSES": ["config.auth.ResilientScopedRateThrottle"],
    "DEFAULT_THROTTLE_RATES": {
        "query": env("RAG_QUERY_RATE", default="30/min"),
        "documents": env("RAG_DOCUMENTS_RATE", default="120/min"),
    },
    "UNAUTHENTICATED_USER": None,
    "NUM_PROXIES": 1,
    "DEFAULT_RENDERER_CLASSES": ["rest_framework.renderers.JSONRenderer"],
    "DEFAULT_PAGINATION_CLASS": "rest_framework.pagination.LimitOffsetPagination",
    "PAGE_SIZE": 50,
}

# --- Celery ---

REDIS_URL = env("REDIS_URL", default="redis://localhost:6379/0")
CELERY_BROKER_URL = REDIS_URL
CELERY_RESULT_BACKEND = None
CELERY_TASK_ACKS_LATE = True
CELERY_TASK_REJECT_ON_WORKER_LOST = True
CELERY_WORKER_PREFETCH_MULTIPLIER = 1
CELERY_TASK_ALWAYS_EAGER = env.bool("CELERY_TASK_ALWAYS_EAGER", default=False)
CELERY_BROKER_CONNECTION_RETRY_ON_STARTUP = True
CELERY_TASK_TIME_LIMIT = env.int("CELERY_TASK_TIME_LIMIT", default=3600)
CELERY_TASK_SOFT_TIME_LIMIT = env.int("CELERY_TASK_SOFT_TIME_LIMIT", default=3300)
CELERY_BROKER_TRANSPORT_OPTIONS = {"visibility_timeout": 7200}
CELERY_BEAT_SCHEDULE = {
    "reconcile-ingestion": {"task": "documents.tasks.reconcile_ingestion", "schedule": 60.0},
    "reconcile-token-reservations": {
        "task": "accounts.tasks.reconcile_token_reservations",
        "schedule": 60.0,
        "options": {"expires": 300},
    },
    "refresh-normattiva": {
        "task": "documents.tasks.refresh_normattiva",
        "schedule": crontab(hour=4, minute=0),
        "options": {"expires": 6 * 3600},
    },
    "sweep-orphan-files": {
        "task": "documents.tasks.sweep_orphan_files",
        "schedule": crontab(hour=5, minute=0),
        "options": {"expires": 6 * 3600},
    },
    "maintain-index": {
        "task": "documents.tasks.maintain_index",
        "schedule": crontab(hour=3, minute=0, day_of_month=1),
        "options": {"expires": 6 * 3600},
    },
    "purge-query-log": {
        "task": "query.tasks.purge_query_log",
        "schedule": crontab(hour=5, minute=30),
        "options": {"expires": 6 * 3600},
    },
    "purge-audit-log": {
        "task": "accounts.tasks.purge_audit_log",
        "schedule": crontab(hour=5, minute=45),
        "options": {"expires": 6 * 3600},
    },
}
QUERY_LOG_RETENTION_DAYS = env.int("QUERY_LOG_RETENTION_DAYS", default=30)
QUERY_LOG_FEEDBACK_RETENTION_DAYS = env.int("QUERY_LOG_FEEDBACK_RETENTION_DAYS", default=365)
QUERY_LOG_STORE_CONTENT = env.bool("QUERY_LOG_STORE_CONTENT", default=True)
AUDIT_LOG_RETENTION_DAYS = env.int("AUDIT_LOG_RETENTION_DAYS", default=365)

# --- Model providers ---

# Chat: openai | anthropic | ollama | fake.  Embeddings: openai | ollama | fake.
LLM_PROVIDER = env("LLM_PROVIDER", default="ollama")
LLM_MODEL = env("LLM_MODEL", default="")  # empty -> provider default
LLM_FALLBACK_PROVIDER = env("LLM_FALLBACK_PROVIDER", default="")
LLM_FALLBACK_MODEL = env("LLM_FALLBACK_MODEL", default="")
check_fallback(provider=LLM_FALLBACK_PROVIDER, model=LLM_FALLBACK_MODEL)
LLM_MAX_OUTPUT_TOKENS = env.int("LLM_MAX_OUTPUT_TOKENS", default=1500)
LLM_TEMPERATURE = env.float("LLM_TEMPERATURE", default=None)  # unset -> provider default
EMBEDDING_PROVIDER = env("EMBEDDING_PROVIDER", default="ollama")
EMBEDDING_MODEL = env("EMBEDDING_MODEL", default="")
EMBEDDING_DIM = 1024
EMBEDDING_BATCH_SIZE = env.int("EMBEDDING_BATCH_SIZE", default=64)
EMBEDDING_CONCURRENCY = env.int("EMBEDDING_CONCURRENCY", default=2)
RAG_EMBED_CACHE_SECONDS = env.int("RAG_EMBED_CACHE_SECONDS", default=24 * 3600)
LLM_PRICES_USD_PER_MTOK = {
    m.strip(): tuple(float(x) for x in p.split(":"))
    for m, _, p in (e.partition("=") for e in env.list("LLM_PRICES_USD_PER_MTOK", default=[]))
}
ALLOWED_METRICS_CIDRS = env.list("ALLOWED_METRICS_CIDRS", default=["127.0.0.1/32", "172.16.0.0/12"])
PROVIDER_TIMEOUT_SECONDS = env.float("PROVIDER_TIMEOUT_SECONDS", default=60.0)
PROVIDER_MAX_CONCURRENT_LLM = env.int("PROVIDER_MAX_CONCURRENT_LLM", default=4)
PROVIDER_MAX_CONCURRENT_EMBEDDINGS = env.int("PROVIDER_MAX_CONCURRENT_EMBEDDINGS", default=8)
PROVIDER_MAX_CONCURRENT_RERANK = env.int("PROVIDER_MAX_CONCURRENT_RERANK", default=4)
PROVIDER_ADMISSION_TTL_SECONDS = env.int("PROVIDER_ADMISSION_TTL_SECONDS", default=7200)
PROVIDER_CIRCUIT_FAILURE_THRESHOLD = env.int("PROVIDER_CIRCUIT_FAILURE_THRESHOLD", default=5)
PROVIDER_CIRCUIT_FAILURE_WINDOW_SECONDS = env.int(
    "PROVIDER_CIRCUIT_FAILURE_WINDOW_SECONDS", default=60
)
PROVIDER_CIRCUIT_COOLDOWN_SECONDS = env.int("PROVIDER_CIRCUIT_COOLDOWN_SECONDS", default=30)

OPENAI_API_KEY = env("OPENAI_API_KEY", default="")
ANTHROPIC_API_KEY = env("ANTHROPIC_API_KEY", default="")
OLLAMA_BASE_URL = env("OLLAMA_BASE_URL", default="http://localhost:11434")
OLLAMA_NUM_CTX = env.int("OLLAMA_NUM_CTX", default=8192)
RAG_MODEL_CONTEXT_TOKENS = env.int("RAG_MODEL_CONTEXT_TOKENS", default=OLLAMA_NUM_CTX)
if RAG_MODEL_CONTEXT_TOKENS <= LLM_MAX_OUTPUT_TOKENS:
    raise ImproperlyConfigured("RAG_MODEL_CONTEXT_TOKENS must exceed LLM_MAX_OUTPUT_TOKENS")
OLLAMA_TIMEOUT_SECONDS = env.float("OLLAMA_TIMEOUT_SECONDS", default=180.0)

# --- RAG behaviour ---

CHUNK_TARGET_TOKENS = env.int("CHUNK_TARGET_TOKENS", default=600)
CHUNK_MAX_TOKENS = env.int("CHUNK_MAX_TOKENS", default=800)
CHUNK_OVERLAP_TOKENS = env.int("CHUNK_OVERLAP_TOKENS", default=80)
CHUNK_MIN_TOKENS = env.int("CHUNK_MIN_TOKENS", default=150)
RAG_DEFAULT_TOP_K = env.int("RAG_DEFAULT_TOP_K", default=6)
RAG_MAX_TOP_K = 20
QUERY_LOG_ENABLED = env.bool("QUERY_LOG_ENABLED", default=True)
TOKEN_RESERVATION_TTL_SECONDS = env.int("TOKEN_RESERVATION_TTL_SECONDS", default=2 * 3600)
TOKEN_RESERVATION_RETENTION_DAYS = env.int("TOKEN_RESERVATION_RETENTION_DAYS", default=7)
RAG_GENERATION_DEADLINE_SECONDS = env.int(
    "RAG_GENERATION_DEADLINE_SECONDS", default=default_generation_deadline(LLM_PROVIDER)
)
check_generation_deadline(RAG_GENERATION_DEADLINE_SECONDS)
RAG_REQUEST_DEADLINE_SECONDS = env.int(
    "RAG_REQUEST_DEADLINE_SECONDS", default=default_generation_deadline(LLM_PROVIDER) + 60
)
if RAG_REQUEST_DEADLINE_SECONDS <= 0:
    raise ImproperlyConfigured("RAG_REQUEST_DEADLINE_SECONDS must be > 0")
if max(PROVIDER_TIMEOUT_SECONDS, OLLAMA_TIMEOUT_SECONDS) > RAG_REQUEST_DEADLINE_SECONDS:
    raise ImproperlyConfigured(
        "provider timeouts must not exceed RAG_REQUEST_DEADLINE_SECONDS; align the settings"
    )
if PROVIDER_ADMISSION_TTL_SECONDS <= RAG_REQUEST_DEADLINE_SECONDS:
    raise ImproperlyConfigured(
        "PROVIDER_ADMISSION_TTL_SECONDS must exceed RAG_REQUEST_DEADLINE_SECONDS"
    )
QUERY_MAX_CONCURRENT_GLOBAL = env.int("QUERY_MAX_CONCURRENT_GLOBAL", default=32)
QUERY_MAX_CONCURRENT_PER_KEY = env.int("QUERY_MAX_CONCURRENT_PER_KEY", default=4)
RAG_RETRIEVAL_TIMEOUT_MS = env.int("RAG_RETRIEVAL_TIMEOUT_MS", default=5000)
RAG_MIN_SCORE = env.float("RAG_MIN_SCORE", default=0.55)
RAG_MAX_CONTEXT_TOKENS = env.int("RAG_MAX_CONTEXT_TOKENS", default=6000)
RAG_CANDIDATES = env.int("RAG_CANDIDATES", default=50)
RAG_HNSW_EF_SEARCH = env.int("RAG_HNSW_EF_SEARCH", default=100)
RAG_TEXT_WEIGHT = env.float("RAG_TEXT_WEIGHT", default=0.0)
RAG_TEXT_RERANK_CANDIDATES = env.int("RAG_TEXT_RERANK_CANDIDATES", default=0)
RERANK_PROVIDER = env("RERANK_PROVIDER", default="none")
RERANK_URL = env("RERANK_URL", default="")
RERANK_TIMEOUT_SECONDS = env.float("RERANK_TIMEOUT_SECONDS", default=10.0)
RAG_MIN_RERANK_SCORE = env.float("RAG_MIN_RERANK_SCORE", default=0.06)
check_candidates(candidates=RAG_CANDIDATES, ef_search=RAG_HNSW_EF_SEARCH)
check_rerank_batch(
    provider=RERANK_PROVIDER,
    candidates=RAG_CANDIDATES,
    text_candidates=RAG_TEXT_RERANK_CANDIDATES,
)

INGEST_MAX_FILE_BYTES = env.int("INGEST_MAX_FILE_BYTES", default=20 * 1024 * 1024)
REQUEST_MAX_BODY_BYTES = env.int("REQUEST_MAX_BODY_BYTES", default=1024 * 1024)
INGEST_DAILY_DOCUMENTS_PER_KEY = env.int("INGEST_DAILY_DOCUMENTS_PER_KEY", default=100)
INGEST_DAILY_BYTES_PER_KEY = env.int("INGEST_DAILY_BYTES_PER_KEY", default=200 * 1024 * 1024)
INGEST_DAILY_CHUNKS_PER_KEY = env.int("INGEST_DAILY_CHUNKS_PER_KEY", default=50_000)
INGEST_DAILY_DOCUMENTS_PER_COLLECTION = env.int(
    "INGEST_DAILY_DOCUMENTS_PER_COLLECTION", default=1000
)
INGEST_DAILY_BYTES_PER_COLLECTION = env.int(
    "INGEST_DAILY_BYTES_PER_COLLECTION", default=2 * 1024 * 1024 * 1024
)
INGEST_DAILY_CHUNKS_PER_COLLECTION = env.int("INGEST_DAILY_CHUNKS_PER_COLLECTION", default=500_000)
INGEST_MAX_PDF_PAGES = env.int("INGEST_MAX_PDF_PAGES", default=2000)
INGEST_MAX_SECTIONS_PER_DOCUMENT = env.int("INGEST_MAX_SECTIONS_PER_DOCUMENT", default=50_000)
INGEST_MAX_CHUNKS_PER_DOCUMENT = env.int("INGEST_MAX_CHUNKS_PER_DOCUMENT", default=20_000)
INGEST_MAX_EXTRACTED_CHARS = env.int("INGEST_MAX_EXTRACTED_CHARS", default=20_000_000)
INGEST_PARSE_ISOLATION = env.bool("INGEST_PARSE_ISOLATION", default=True)
INGEST_PARSE_TIMEOUT_SECONDS = env.int("INGEST_PARSE_TIMEOUT_SECONDS", default=60)
INGEST_PARSE_MEMORY_MB = env.int("INGEST_PARSE_MEMORY_MB", default=512)
INGEST_RESERVATION_RETENTION_DAYS = env.int("INGEST_RESERVATION_RETENTION_DAYS", default=30)
INGEST_REQUEUE_AFTER_SECONDS = env.int("INGEST_REQUEUE_AFTER_SECONDS", default=900)
INGEST_STALE_LEASE_SECONDS = env.int("INGEST_STALE_LEASE_SECONDS", default=15 * 60)
CORPUS_DIR = Path(env("CORPUS_DIR", default=str(BASE_DIR / "var" / "corpus")))
NORMATTIVA_CONSTITUTION_REVIEW = env("NORMATTIVA_CONSTITUTION_REVIEW", default="")

# --- Logging ---

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "plain": {"format": "%(asctime)s %(levelname)s %(name)s %(message)s"},
        "json": {"()": "config.logging.JsonFormatter"},
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": env("LOG_FORMAT", default="json"),
        }
    },
    "root": {"handlers": ["console"], "level": env("LOG_LEVEL", default="INFO")},
    "loggers": {"httpx": {"level": "WARNING"}},
}
