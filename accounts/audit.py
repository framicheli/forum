"""Structured administrative audit records with no bearer tokens or source contents."""

from __future__ import annotations

from typing import Any

from config.logging import request_id_var

from .models import AuditEvent


def record_audit(
    action: str,
    *,
    actor: AuditEvent.Actor,
    target_type: str,
    target_id: str | int,
    actor_key_id: str = "",
    metadata: dict[str, Any] | None = None,
    request_id: str | None = None,
) -> AuditEvent:
    """Write inside the caller's transaction when the action and audit must be atomic."""
    return AuditEvent.objects.create(
        action=action,
        actor=actor,
        actor_key_id=actor_key_id,
        target_type=target_type,
        target_id=str(target_id),
        request_id=request_id_var.get() if request_id is None else request_id,
        metadata=metadata or {},
    )
