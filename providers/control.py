"""Shared admission limits and circuit breakers for model-provider calls."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
import uuid
from dataclasses import dataclass

from django.conf import settings
from django.core.cache import cache

from .base import TransientProviderError

logger = logging.getLogger(__name__)


class ProviderOverloaded(TransientProviderError):
    """Admission was rejected without contacting the provider."""


class CircuitOpen(TransientProviderError):
    """The provider circuit is open, or its single recovery probe is already running."""


_local_lock = threading.Lock()
_local_active: dict[str, int] = {}


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:24]


@dataclass(slots=True)
class AdmissionLease:
    local_key: str
    shared_key: str | None
    token: str
    released: bool = False

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        _local_release(self.local_key)
        if self.shared_key is None:
            return
        try:
            # A cache flush or early expiry may have reassigned the slot.
            if cache.get(self.shared_key) == self.token:
                cache.delete(self.shared_key)
        except Exception:
            logger.warning("admission lease release failed", exc_info=True)

    def __enter__(self) -> AdmissionLease:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def _local_acquire(key: str, limit: int) -> bool:
    with _local_lock:
        active = _local_active.get(key, 0)
        if active >= limit:
            return False
        _local_active[key] = active + 1
        return True


def _local_release(key: str) -> None:
    with _local_lock:
        active = _local_active.get(key, 1) - 1
        if active > 0:
            _local_active[key] = active
        else:
            _local_active.pop(key, None)


def acquire_slot(name: str, identity: str, limit: int, ttl: int) -> AdmissionLease | None:
    """Acquire one local + shared slot, or raise ProviderOverloaded without waiting.

    cache.add is atomic on both Redis and locmem. If the shared cache is down, the local bound
    still protects this process and the error never masks the provider's own result/exception.
    """
    if limit <= 0:
        return None
    scope = f"{name}:{identity}"
    local_key = f"{scope}:{limit}"
    if not _local_acquire(local_key, limit):
        raise ProviderOverloaded(f"{name} concurrency limit reached")
    prefix = f"admit:{_digest(scope)}"
    token = uuid.uuid4().hex
    shared_key: str | None = None
    try:
        for slot in range(limit):
            candidate = f"{prefix}:{slot}"
            try:
                if cache.add(candidate, token, ttl):
                    shared_key = candidate
                    break
            except Exception:
                logger.warning("shared admission unavailable; using local limit", exc_info=True)
                break
        else:
            raise ProviderOverloaded(f"{name} concurrency limit reached")
    except BaseException:
        if shared_key is None:
            _local_release(local_key)
        raise
    return AdmissionLease(local_key, shared_key, token)


def _provider_identity(obj: object, kind: str) -> str:
    return f"{kind}:{getattr(obj, 'name', kind)}:{getattr(obj, 'model', '')}"


def _circuit_keys(identity: str) -> tuple[str, str, str]:
    prefix = f"provider-circuit:{_digest(identity)}"
    return prefix + ":open", prefix + ":failures", prefix + ":probe"


def circuit_before(obj: object, kind: str) -> None:
    if settings.PROVIDER_CIRCUIT_FAILURE_THRESHOLD <= 0:
        return
    identity = _provider_identity(obj, kind)
    open_key, _, probe_key = _circuit_keys(identity)
    try:
        opened_at = cache.get(open_key)
        if not opened_at:
            return
        cooldown = settings.PROVIDER_CIRCUIT_COOLDOWN_SECONDS
        if time.time() - float(opened_at) < cooldown:
            raise CircuitOpen(f"{identity} circuit is open")
        probe_ttl = max(cooldown, settings.RAG_REQUEST_DEADLINE_SECONDS)
        if not cache.add(probe_key, 1, probe_ttl):
            raise CircuitOpen(f"{identity} recovery probe is already running")
    except CircuitOpen:
        raise
    except Exception:
        logger.warning("provider circuit read failed; allowing call", exc_info=True)


def circuit_success(obj: object, kind: str) -> None:
    keys = _circuit_keys(_provider_identity(obj, kind))
    try:
        cache.delete_many(keys)
    except Exception:
        logger.warning("provider circuit success reset failed", exc_info=True)


def circuit_failure(obj: object, kind: str) -> None:
    threshold = settings.PROVIDER_CIRCUIT_FAILURE_THRESHOLD
    if threshold <= 0:
        return
    identity = _provider_identity(obj, kind)
    open_key, failures_key, probe_key = _circuit_keys(identity)
    try:
        added = cache.add(failures_key, 1, settings.PROVIDER_CIRCUIT_FAILURE_WINDOW_SECONDS)
        failures = 1 if added else cache.incr(failures_key)
        if failures >= threshold:
            # Persist the timestamp until success; its value, not key expiry, controls cooldown.
            cache.set(open_key, time.time(), None)
            cache.delete(failures_key)
        cache.delete(probe_key)
    except Exception:
        logger.warning("provider circuit failure update failed", exc_info=True)


def provider_lease(obj: object, kind: str) -> AdmissionLease | None:
    limits = {
        "llm": settings.PROVIDER_MAX_CONCURRENT_LLM,
        "llm_fallback": settings.PROVIDER_MAX_CONCURRENT_LLM,
        "embeddings": settings.PROVIDER_MAX_CONCURRENT_EMBEDDINGS,
        "rerank": settings.PROVIDER_MAX_CONCURRENT_RERANK,
    }
    return acquire_slot(
        f"provider:{kind}",
        _provider_identity(obj, kind),
        limits.get(kind, 0),
        settings.PROVIDER_ADMISSION_TTL_SECONDS,
    )
