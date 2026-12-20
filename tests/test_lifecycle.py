from __future__ import annotations

import os
import time
from datetime import timedelta
from unittest.mock import patch

import pytest
from django.core.cache import cache
from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.core.management import CommandError, call_command
from django.db import connection
from django.utils import timezone

from documents import tasks as document_tasks
from query import tasks as query_tasks
from query.models import QueryLog


def _age(name: str, hours: float) -> None:
    path = default_storage.path(name)
    t = time.time() - hours * 3600
    os.utime(path, (t, t))


def test_orphan_sweep_keeps_referenced_and_recent_files(make_document):
    referenced = make_document("# a\n\nbody")
    ref_name = referenced.file.name
    _age(ref_name, 72)  # old but referenced
    old = default_storage.save("documents/old-orphan.md", ContentFile(b"x"))
    _age(old, 48)
    recent = default_storage.save("documents/recent-orphan.md", ContentFile(b"x"))
    other = default_storage.save("elsewhere/old.md", ContentFile(b"x"))
    _age(other, 48)

    call_command("sweep_orphan_files", dry_run=True)
    assert default_storage.exists(old)

    call_command("sweep_orphan_files")
    assert not default_storage.exists(old)
    assert default_storage.exists(ref_name)
    assert default_storage.exists(recent)
    assert default_storage.exists(other)


def _log(request_id: str, days: int, feedback: int | None = None) -> None:
    log = QueryLog.objects.create(
        request_id=request_id,
        question="q",
        answer="a",
        found=True,
        grounded=True,
        truncated=False,
        input_tokens=1,
        output_tokens=1,
        latency_ms=1.0,
        feedback=feedback,
    )
    QueryLog.objects.filter(pk=log.pk).update(created_at=timezone.now() - timedelta(days=days))


@pytest.mark.django_db
def test_query_log_purge_respects_retention_and_feedback(settings):
    settings.QUERY_LOG_RETENTION_DAYS = 30
    _log("fresh", 1)
    _log("old", 31)
    _log("old-fb", 31, feedback=1)
    _log("ancient-fb", 366, feedback=-1)

    call_command("purge_query_log", dry_run=True)
    assert QueryLog.objects.count() == 4

    call_command("purge_query_log")
    assert set(QueryLog.objects.values_list("request_id", flat=True)) == {"fresh", "old-fb"}


def test_refresh_task_invokes_seed_with_refresh():
    with patch.object(document_tasks, "call_command") as cc:
        document_tasks.refresh_normattiva()
    cc.assert_called_once_with("seed_normattiva", refresh=True)


def test_refresh_task_skips_when_locked():
    cache.add("lock:refresh-normattiva", 1, 60)
    with patch.object(document_tasks, "call_command") as cc:
        document_tasks.refresh_normattiva()
    cc.assert_not_called()


def test_beat_tasks_call_commands():
    with patch.object(document_tasks, "call_command") as cc:
        document_tasks.sweep_orphan_files()
    cc.assert_called_once_with("sweep_orphan_files")
    with patch.object(query_tasks, "call_command") as cc:
        query_tasks.purge_query_log()
    cc.assert_called_once_with("purge_query_log")


def test_maintain_index_runs_outside_a_transaction():
    seen: list[tuple[str, bool]] = []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql):
            seen.append((sql, connection.in_atomic_block))

    with patch.object(connection, "cursor", return_value=Cursor()):
        call_command("maintain_index")
    assert seen == [
        ("VACUUM (ANALYZE) documents_chunk", False),
        ("REINDEX INDEX CONCURRENTLY chunk_embedding_hnsw", False),
        ("REINDEX INDEX CONCURRENTLY chunk_search_gin", False),
        ("REINDEX INDEX CONCURRENTLY chunk_article_idx", False),
    ]


def test_maintain_index_continues_after_failure_and_exits_nonzero():
    ran: list[str] = []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql):
            ran.append(sql)
            if "hnsw" in sql:
                raise RuntimeError("boom")

    with (
        patch.object(connection, "cursor", return_value=Cursor()),
        pytest.raises(CommandError, match="chunk_embedding_hnsw"),
    ):
        call_command("maintain_index")
    assert len(ran) == 4


def test_maintain_task_skips_when_locked():
    cache.add("lock:maintain-index", 1, 60)
    with patch.object(document_tasks, "call_command") as cc:
        document_tasks.maintain_index()
    cc.assert_not_called()
