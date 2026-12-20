from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from django.conf import settings
from django.db.models import Q
from django.utils import timezone
from rest_framework.authentication import BaseAuthentication
from rest_framework.exceptions import AuthenticationFailed
from rest_framework.permissions import BasePermission
from rest_framework.request import Request
from rest_framework.throttling import ScopedRateThrottle

from accounts.models import ApiKey, hash_key

logger = logging.getLogger(__name__)


class ApiKeyUser:
    is_authenticated = True

    def __init__(self, key_hash: str) -> None:
        self.pk = key_hash[:12]


class ApiKeyAuthentication(BaseAuthentication):
    def authenticate(self, request: Request) -> tuple[ApiKeyUser, ApiKey] | None:
        scheme, _, presented = request.META.get("HTTP_AUTHORIZATION", "").partition(" ")
        presented = presented.strip()
        if scheme.lower() != "bearer" or not presented:
            return None
        key = ApiKey.objects.filter(key_hash=hash_key(presented), is_active=True).first()
        if key is None:
            raise AuthenticationFailed("Invalid API key.")
        now = timezone.now()
        ApiKey.objects.filter(
            Q(last_used_at__isnull=True) | Q(last_used_at__lt=now - timedelta(seconds=60)),
            pk=key.pk,
        ).update(last_used_at=now)
        return ApiKeyUser(key.key_hash), key

    def authenticate_header(self, request: Request) -> str:
        return "Bearer"


class ApiKeyRequired(BasePermission):
    def has_permission(self, request: Request, view: Any) -> bool:
        if not settings.RAG_REQUIRE_API_KEY:
            return True
        return bool(request.user and request.user.is_authenticated)


class ResilientScopedRateThrottle(ScopedRateThrottle):
    def allow_request(self, request: Request, view: Any) -> bool:
        try:
            return super().allow_request(request, view)
        except Exception:
            logger.warning("throttle cache unavailable; allowing request", exc_info=False)
            return True
