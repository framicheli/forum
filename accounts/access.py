"""The one place that decides which collections a request may read or write."""

from __future__ import annotations

from typing import Any

from django.conf import settings
from django.db.models import QuerySet
from rest_framework import status
from rest_framework.response import Response

from config.logging import request_id_var
from documents.models import Collection

from .models import ApiKey


def readable_collections(auth: Any) -> QuerySet[Collection]:
    """`auth` is `request.auth`: an ApiKey, or None for an anonymous caller."""
    if isinstance(auth, ApiKey):
        return auth.readable()
    if settings.RAG_REQUIRE_API_KEY:  # unreachable behind ApiKeyRequired; fail closed anyway
        return Collection.objects.none()
    return Collection.objects.all()  # dev-only anonymous mode: like a migrated env key


def writable_collections(auth: Any) -> QuerySet[Collection]:
    if isinstance(auth, ApiKey):
        return auth.writable()
    if settings.RAG_REQUIRE_API_KEY:
        return Collection.objects.none()
    return Collection.objects.filter(slug="uploads")


def collection_forbidden(slugs: list[str]) -> Response:
    return Response(
        {
            "error": {
                "code": "collection_forbidden",
                "message": f"This API key has no access to collection(s): {', '.join(slugs)}.",
            },
            "request_id": request_id_var.get(),
        },
        status=status.HTTP_403_FORBIDDEN,
    )
