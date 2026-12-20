from __future__ import annotations

from celery import shared_task
from django.core.management import call_command


@shared_task
def purge_query_log() -> None:
    call_command("purge_query_log")
