"""Maintenance of conservative token reservations left by crashed requests."""

from celery import shared_task
from django.core.management import call_command

from .usage import reconcile_expired_reservations


@shared_task
def reconcile_token_reservations() -> int:
    return reconcile_expired_reservations()


@shared_task
def purge_audit_log() -> None:
    call_command("purge_audit_log")
