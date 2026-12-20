from __future__ import annotations

import json
import logging

from config.logging import JsonFormatter, document_id_var, request_id_var


def test_json_log_line_carries_request_id():
    token = request_id_var.set("req_abc")
    try:
        record = logging.getLogger("t").makeRecord("t", logging.INFO, "f", 1, "hi %s", ("x",), None)
        record.document_id = 7
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert line["msg"] == "hi x"
    assert line["request_id"] == "req_abc"
    assert line["level"] == "INFO"
    assert line["document_id"] == 7
    assert "exc" not in line


def test_incoming_request_id_is_propagated_when_valid_and_replaced_when_not(client):
    assert client.get("/healthz", HTTP_X_REQUEST_ID="abc-123")["X-Request-ID"] == "abc-123"
    for bad in ("bad id!", "x" * 65):
        assert client.get("/healthz", HTTP_X_REQUEST_ID=bad)["X-Request-ID"].startswith("req_")
    assert client.get("/healthz")["X-Request-ID"].startswith("req_")


def test_extra_cannot_override_core_fields():
    record = logging.getLogger("t").makeRecord("t", logging.INFO, "f", 1, "m", (), None)
    record.request_id = "evil"
    record.level = "evil"
    line = json.loads(JsonFormatter().format(record))
    assert line["request_id"] == "-" and line["level"] == "INFO"


def test_celery_hooks_tag_task_logs_and_restore_previous_context():
    from config.logging import document_id_var
    from documents.tasks import _restore_log_context, _tag_logs_with_task, ingest_document

    token = request_id_var.set("req_outer")
    try:
        _tag_logs_with_task(task_id="t1", task=ingest_document, args=(42,))
        record = logging.getLogger("t").makeRecord("t", logging.INFO, "f", 1, "m", (), None)
        line = json.loads(JsonFormatter().format(record))
        assert line["request_id"] == "task_t1" and line["document_id"] == 42
        _restore_log_context(task_id="t1")
        assert request_id_var.get() == "req_outer"
        assert document_id_var.get() is None
    finally:
        request_id_var.reset(token)


def test_log_format_setting_selects_formatter():
    from django.conf import settings

    handler: dict[str, str] = settings.LOGGING["handlers"]["console"]  # type: ignore[index]
    assert handler["formatter"] == "json"  # default; LOG_FORMAT=plain switches it


def test_other_tasks_get_no_document_id():
    from types import SimpleNamespace

    from documents.tasks import _restore_log_context, _tag_logs_with_task

    _tag_logs_with_task(task_id="t2", task=SimpleNamespace(name="other"), args=(42,))
    assert document_id_var.get() is None
    _restore_log_context(task_id="t2")


def test_enqueue_failure_log_has_structured_document_id(caplog):
    from unittest import mock

    from documents.services import publish_ingestion

    with mock.patch("documents.tasks.ingest_document.delay", side_effect=RuntimeError("down")):
        publish_ingestion(7, 1)
    record = next(r for r in caplog.records if "enqueue failed" in r.getMessage())
    assert json.loads(JsonFormatter().format(record))["document_id"] == 7
