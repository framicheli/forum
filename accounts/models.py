from __future__ import annotations

import hashlib

from django.db import models
from django.db.models import Q, QuerySet

from documents.models import Collection


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class ApiKey(models.Model):
    """A bearer key. Only its sha256 is stored; the plaintext is shown once at creation."""

    name = models.CharField(max_length=100)
    prefix = models.CharField(max_length=8, db_index=True)  # safe to show in logs and listings
    key_hash = models.CharField(max_length=64, unique=True)
    read_collections = models.ManyToManyField(Collection, blank=True, related_name="+")
    write_collections = models.ManyToManyField(Collection, blank=True, related_name="+")
    daily_token_budget = models.PositiveBigIntegerField(null=True, blank=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    last_used_at = models.DateTimeField(null=True, blank=True)

    def __str__(self) -> str:
        return f"{self.name} ({self.prefix})"

    def readable(self) -> QuerySet[Collection]:
        return Collection.objects.filter(
            Q(public=True) | Q(pk__in=self.read_collections.values("pk"))
        )

    def writable(self) -> QuerySet[Collection]:
        return self.write_collections.all()


class AuditEvent(models.Model):
    """Administrative/security event; deliberately excludes secrets and document contents."""

    class Actor(models.TextChoices):
        API_KEY = "api_key"
        MANAGEMENT = "management"
        SYSTEM = "system"

    actor = models.CharField(max_length=16, choices=Actor.choices)
    actor_key_id = models.CharField(max_length=12, blank=True)
    action = models.CharField(max_length=64, db_index=True)
    target_type = models.CharField(max_length=64)
    target_id = models.CharField(max_length=128)
    request_id = models.CharField(max_length=64, blank=True)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        indexes = [
            models.Index(
                fields=["target_type", "target_id", "created_at"], name="audit_target_day_idx"
            )
        ]

    def __str__(self) -> str:
        return f"{self.action} {self.target_type}:{self.target_id}"


class DailyTokenUsage(models.Model):
    """Atomic hard-budget accounting, independent of the optional query log."""

    key_hash = models.CharField(max_length=64)
    day = models.DateField()
    used_tokens = models.PositiveBigIntegerField(default=0)
    reserved_tokens = models.PositiveBigIntegerField(default=0)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["key_hash", "day"], name="daily_token_usage_unique")
        ]
        indexes = [models.Index(fields=["key_hash", "day"], name="daily_usage_key_day_idx")]

    def __str__(self) -> str:
        return f"{self.key_hash[:12]} {self.day}: {self.used_tokens}+{self.reserved_tokens}"


class TokenReservation(models.Model):
    """One logical condense/generate call's reservation, settled to actual usage."""

    id = models.UUIDField(primary_key=True)
    key_hash = models.CharField(max_length=64)
    day = models.DateField()
    tokens = models.PositiveBigIntegerField()
    actual_tokens = models.PositiveBigIntegerField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    expires_at = models.DateTimeField()
    settled_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        indexes = [
            models.Index(fields=["settled_at", "expires_at"], name="token_reservation_expiry_idx")
        ]

    def __str__(self) -> str:
        return f"{self.id} ({self.tokens} tokens)"
