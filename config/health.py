"""Liveness endpoints"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import redis
from django.conf import settings
from django.core.cache import cache
from django.db import connection
from django.http import HttpRequest, JsonResponse
from rest_framework.decorators import (
    api_view,
    authentication_classes,
    permission_classes,
    throttle_classes,
)

logger = logging.getLogger(__name__)

PROVIDER_STATUS_TTL = 30


def mark_provider(kind: str, ok: bool) -> None:
    try:
        cache.set(f"provider_status:{kind}", "ok" if ok else "degraded", PROVIDER_STATUS_TTL)
    except Exception:
        logger.warning("could not record provider status for %s", kind, exc_info=True)


def provider_status(kind: str) -> str:
    try:
        return str(cache.get(f"provider_status:{kind}", "skipped"))
    except Exception:
        logger.warning("could not read provider status for %s", kind, exc_info=True)
        return "unknown"


def _database() -> None:
    with connection.cursor() as cursor:
        cursor.execute("SELECT 1")


def _redis() -> None:
    with redis.Redis.from_url(
        settings.CELERY_BROKER_URL, socket_timeout=1, socket_connect_timeout=1
    ) as client:
        client.ping()


def _check(probe: Callable[[], object]) -> str:
    try:
        probe()
    except Exception:
        logger.warning("readyz check %s failed", probe.__name__.strip("_"), exc_info=True)
        return "failed"
    return "ok"


def _open(view: Callable[..., Any]) -> Callable[..., Any]:
    for decorator in (throttle_classes([]), permission_classes([]), authentication_classes([])):
        view = decorator(view)
    return api_view(["GET"])(view)


@_open
def healthz(_request: HttpRequest) -> JsonResponse:
    return JsonResponse({"status": "ok"})


@_open
def readyz(_request: HttpRequest) -> JsonResponse:
    checks = {
        "database": _check(_database),
        "redis": _check(_redis),
        "llm": provider_status("llm"),
        "embeddings": provider_status("embeddings"),
        "llm_fallback": provider_status("llm_fallback"),
        "rerank": provider_status("rerank"),
    }
    ready = checks["database"] == checks["redis"] == "ok"
    return JsonResponse(
        {"status": "ok" if ready else "failed", "checks": checks}, status=200 if ready else 503
    )
