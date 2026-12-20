from __future__ import annotations

import hashlib

from django.conf import settings
from django.db import transaction
from django.db.models import QuerySet
from django.urls import reverse
from rest_framework import mixins, status, viewsets
from rest_framework.exceptions import NotFound
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.request import Request
from rest_framework.response import Response

from accounts.access import collection_forbidden, readable_collections, writable_collections
from accounts.audit import record_audit
from accounts.models import ApiKey, AuditEvent

from .ingestion import detect_format
from .models import Document
from .quotas import IngestionQuotaExceeded, reserve_submission
from .serializers import DocumentCreateSerializer, DocumentSerializer
from .services import delete_document, resubmit


def _actor(request: Request) -> AuditEvent.Actor:
    return AuditEvent.Actor.API_KEY if isinstance(request.auth, ApiKey) else AuditEvent.Actor.SYSTEM


def _actor_key_id(request: Request) -> str:
    return getattr(request.user, "pk", "") or ""


class DocumentViewSet(
    mixins.ListModelMixin,
    mixins.RetrieveModelMixin,
    mixins.DestroyModelMixin,
    viewsets.GenericViewSet[Document],
):
    serializer_class = DocumentSerializer
    parser_classes = [MultiPartParser, FormParser, JSONParser]
    throttle_scope = "documents"

    def get_queryset(self) -> QuerySet[Document]:
        # Unreadable collections' documents are invisible: their ids 404, not 403.
        return Document.objects.filter(collection__in=readable_collections(self.request.auth))

    def destroy(self, request: Request, *args: object, **kwargs: object) -> Response:
        document = self.get_object()  # 404 unless readable
        collection = document.collection
        if collection is None:
            raise NotFound  # collection-less documents are invisible everywhere else
        if not writable_collections(request.auth).filter(pk=collection.pk):
            return collection_forbidden([collection.slug])
        with transaction.atomic():
            delete_document(document)
            record_audit(
                "document.delete",
                actor=_actor(request),
                actor_key_id=_actor_key_id(request),
                target_type="document",
                target_id=document.pk,
                metadata={"collection": collection.slug, "source_uri": document.source_uri},
            )
        return Response(status=status.HTTP_204_NO_CONTENT)

    def create(self, request: Request) -> Response:
        """Accept a file or URL, upsert the Document, queue ingestion, return 202 immediately."""
        incoming = DocumentCreateSerializer(data=request.data)
        incoming.is_valid(raise_exception=True)
        data = incoming.validated_data

        slug = data.get("collection") or "uploads"
        collection = writable_collections(request.auth).filter(slug=slug).first()
        if collection is None:
            return collection_forbidden([slug])
        try:
            with transaction.atomic():
                if upload := data.get("file"):
                    if key := data.get("key"):
                        source_uri = f"upload:key:{key}"
                    else:
                        digest = hashlib.sha256()
                        for chunk in upload.chunks():
                            digest.update(chunk)
                        upload.seek(0)
                        source_uri = f"upload:sha256:{digest.hexdigest()}"
                    fmt = detect_format(upload.name) or "text"
                else:
                    source_uri = data["url"]
                    fmt = detect_format(source_uri) or ""  # sniffed on fetch

                document, _ = Document.objects.select_for_update().get_or_create(
                    collection=collection,
                    source_uri=source_uri,
                    # 0: resubmit() below bumps it to 1, the first generation.
                    defaults={"format": fmt, "generation": 0},
                )
                document.title = data.get("title") or document.title
                document.source_url = data.get("source_url") or (
                    source_uri if source_uri.startswith("http") else document.source_url
                )
                document.format = fmt
                reserve_submission(
                    document,
                    key_hash=request.auth.key_hash if isinstance(request.auth, ApiKey) else "",
                    bytes_reserved=(upload.size if upload else settings.INGEST_MAX_FILE_BYTES),
                    is_url=not upload,
                )
                resubmit(
                    document,
                    new_file=(upload.name, upload) if upload else None,
                    clear_file=not upload,  # re-fetch the URL on re-submission
                )
                record_audit(
                    "document.submit",
                    actor=_actor(request),
                    actor_key_id=_actor_key_id(request),
                    target_type="document",
                    target_id=document.pk,
                    metadata={
                        "collection": collection.slug,
                        "source_uri": source_uri,
                        "format": fmt,
                        "generation": document.generation,
                        "kind": "url" if not upload else "upload",
                    },
                )
        except IngestionQuotaExceeded as exc:
            return Response(
                {"error": {"code": "ingestion_quota_exceeded", "message": str(exc)}},
                status=status.HTTP_429_TOO_MANY_REQUESTS,
            )

        body = DocumentSerializer(document).data
        location = reverse("document-detail", args=[document.pk])
        return Response(
            body,
            status=status.HTTP_202_ACCEPTED,
            headers={"Location": location},
        )
