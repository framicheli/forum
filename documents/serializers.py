from __future__ import annotations

from typing import Any

from django.conf import settings
from django.core.files.uploadedfile import UploadedFile
from django.core.validators import RegexValidator
from rest_framework import serializers

from .ingestion import detect_format
from .models import Document


class DocumentSerializer(serializers.ModelSerializer[Document]):
    collection = serializers.SlugRelatedField(  # type: ignore[var-annotated]
        slug_field="slug", read_only=True
    )

    class Meta:
        model = Document
        fields = [
            "id",
            "title",
            "collection",
            "source_uri",
            "source_url",
            "format",
            "status",
            "error",
            "attempts",
            "chunk_count",
            "ingested_at",
            "published_generation",
            "published_title",
            "published_valid_as_of",
            "published_at",
            "created_at",
            "updated_at",
        ]
        read_only_fields = fields


class DocumentCreateSerializer(serializers.Serializer[dict[str, Any]]):
    """Either a multipart `file` or a JSON/form `url`, never both."""

    # Optional for backward compatibility; the view defaults it to "uploads" and resolves it
    # against the key's writable collections (unknown and unwritable are both 403).
    collection = serializers.SlugField(required=False)
    file = serializers.FileField(required=False)
    url = serializers.URLField(required=False, max_length=1000)
    key = serializers.CharField(
        required=False, max_length=200, validators=[RegexValidator(r"^[\w.\-/:]+$")]
    )
    title = serializers.CharField(required=False, allow_blank=True, max_length=500)
    source_url = serializers.URLField(required=False, allow_blank=True, max_length=1000)

    def validate_file(self, value: UploadedFile[bytes]) -> UploadedFile[bytes]:
        if value.size is not None and value.size > settings.INGEST_MAX_FILE_BYTES:
            raise serializers.ValidationError(
                f"File exceeds {settings.INGEST_MAX_FILE_BYTES} bytes."
            )
        if detect_format(value.name or "") is None:
            raise serializers.ValidationError(
                "Unsupported file type; use .md, .html, .rst, .txt or .pdf."
            )
        return value

    def validate_url(self, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise serializers.ValidationError("Only http(s) URLs are supported.")
        return value

    def validate(self, attrs: dict[str, Any]) -> dict[str, Any]:
        if bool(attrs.get("file")) == bool(attrs.get("url")):
            raise serializers.ValidationError("Provide exactly one of `file` or `url`.")
        if attrs.get("key") and attrs.get("url"):
            raise serializers.ValidationError("`key` applies to file uploads only.")
        return attrs
