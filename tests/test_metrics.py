from __future__ import annotations

import os
import subprocess
import sys

import pytest
from prometheus_client import REGISTRY

from config.metrics import observe_query
from documents.models import Document
from providers import (
    PermanentProviderError,
    ProviderConfigError,
    TransientProviderError,
    _track,
)
from providers.fake import FakeChat
from query.service import QueryResult, answer_question
from query.usage import ModelUsage

from .test_query import chunk, graph_with

pytestmark = pytest.mark.django_db


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_query_records_step_latency_and_tokens(embedder, settings):
    settings.LLM_PRICES_USD_PER_MTOK = {"fake-chat": (1.0, 5.0)}
    graph = graph_with([chunk(1)], FakeChat(reply=lambda _s, _m: "Use it [1]."), embedder)
    labels = {"direction": "in", "model": "fake-chat"}
    before = {
        "embed": sample("rag_query_seconds_count", step="embed"),
        "total": sample("rag_query_seconds_count", step="total"),
        "rerank": sample("rag_query_seconds_count", step="rerank"),
        "tokens": sample("rag_tokens_total", **labels),
        "cost": sample("rag_cost_usd_total", model="fake-chat"),
    }
    result = answer_question("Chi ha pari dignità sociale?", 3, graph=graph, collections=[])
    assert result.input_tokens > 0, "fixture must reach the model"
    assert sample("rag_query_seconds_count", step="embed") == before["embed"] + 1
    assert sample("rag_query_seconds_count", step="total") == before["total"] + 1
    assert sample("rag_query_seconds_count", step="rerank") == before["rerank"]
    assert sample("rag_tokens_total", **labels) == before["tokens"] + result.input_tokens
    expected = (result.input_tokens * 1.0 + result.output_tokens * 5.0) / 1e6
    assert sample("rag_cost_usd_total", model="fake-chat") == pytest.approx(
        before["cost"] + expected
    )


def test_cost_is_priced_per_actual_call_model(settings):
    settings.LLM_PRICES_USD_PER_MTOK = {"primary": (2.0, 10.0), "fallback": (1.0, 5.0)}
    result = QueryResult("r", "a", True, True, False, [], 0, 30, 7, "fallback")
    result.calls = [
        ModelUsage("condense", "primary", 10, 3),
        ModelUsage("generate", "fallback", 20, 4),
    ]
    before = {
        "primary_in": sample("rag_tokens_total", direction="in", model="primary"),
        "fallback_in": sample("rag_tokens_total", direction="in", model="fallback"),
        "primary_cost": sample("rag_cost_usd_total", model="primary"),
        "fallback_cost": sample("rag_cost_usd_total", model="fallback"),
    }

    observe_query(result, None)

    assert sample("rag_tokens_total", direction="in", model="primary") == before["primary_in"] + 10
    assert (
        sample("rag_tokens_total", direction="in", model="fallback") == before["fallback_in"] + 20
    )
    assert sample("rag_cost_usd_total", model="primary") == pytest.approx(
        before["primary_cost"] + 50 / 1e6
    )
    assert sample("rag_cost_usd_total", model="fallback") == pytest.approx(
        before["fallback_cost"] + 40 / 1e6
    )


def test_provider_errors_are_counted_by_kind():
    class Chat:
        name = "fake"

        def complete(self, error):
            raise error

    chat = _track(Chat(), "llm", "complete")
    for error, kind in (
        (TransientProviderError("x"), "transient"),
        (PermanentProviderError("x"), "permanent"),
    ):
        before = sample("rag_provider_errors_total", provider="fake", kind=kind)
        with pytest.raises(type(error)):
            chat.complete(error)
        assert sample("rag_provider_errors_total", provider="fake", kind=kind) == before + 1
    before = sample("rag_provider_errors_total", provider="fake", kind="permanent")
    with pytest.raises(ProviderConfigError):
        chat.complete(ProviderConfigError("x"))
    assert sample("rag_provider_errors_total", provider="fake", kind="permanent") == before


def test_documents_gauge_counts_by_status(client):
    Document.objects.create(source_uri="a", format="text", status=Document.Status.QUEUED)
    Document.objects.create(source_uri="b", format="text", status=Document.Status.READY)
    Document.objects.create(source_uri="c", format="text", status=Document.Status.READY)
    body = client.get("/metrics", REMOTE_ADDR="127.0.0.1").content.decode()
    assert 'rag_documents{status="ready"} 2.0' in body
    assert 'rag_documents{status="queued"} 1.0' in body
    assert 'rag_documents{status="failed"} 0.0' in body
    assert "rag_oldest_queued_seconds" in body


def test_metrics_endpoint_rejects_outside_cidr(client):
    assert client.get("/metrics", REMOTE_ADDR="8.8.8.8").status_code == 403
    assert client.get("/metrics", REMOTE_ADDR="172.18.0.5").status_code == 200
    # Not API-key gated, and X-Forwarded-For is not trusted.
    spoofed = client.get("/metrics", REMOTE_ADDR="8.8.8.8", HTTP_X_FORWARDED_FOR="127.0.0.1")
    assert spoofed.status_code == 403


def test_provider_calls_counted_on_success_and_failure():
    class Chat:
        name = "fake"

        def complete(self, error):
            if error:
                raise error
            return "ok"

    chat = _track(Chat(), "llm", "complete")
    before = sample("rag_provider_calls_total", provider="fake")
    chat.complete(None)
    with pytest.raises(TransientProviderError):
        chat.complete(TransientProviderError("x"))
    assert sample("rag_provider_calls_total", provider="fake") == before + 2


def test_metrics_rejects_missing_or_invalid_remote_addr(client):
    assert client.get("/metrics", REMOTE_ADDR="").status_code == 403
    assert client.get("/metrics", REMOTE_ADDR="not-an-ip").status_code == 403


def _run(code: str, prom_dir: str | None) -> str:
    env = {**os.environ, "DJANGO_SETTINGS_MODULE": "config.settings"}
    env.pop("PROMETHEUS_MULTIPROC_DIR", None)
    if prom_dir:
        env["PROMETHEUS_MULTIPROC_DIR"] = prom_dir
    return subprocess.run(
        [sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True
    ).stdout


def test_metrics_multiprocess_mode(tmp_path):
    # A fresh process: the env var must be honoured at prometheus_client import time.
    out = _run(
        "import django; django.setup()\n"
        "from config import metrics\n"
        "from prometheus_client import CollectorRegistry, generate_latest, multiprocess\n"
        "metrics.PROVIDER_CALLS.labels('probe').inc()\n"
        "r = CollectorRegistry(); multiprocess.MultiProcessCollector(r)\n"
        "print(generate_latest(r).decode())",
        str(tmp_path),
    )
    assert 'rag_provider_calls_total{provider="probe"} 1.0' in out


def test_gunicorn_conf_does_not_import_prometheus_client_at_load():
    out = _run(
        "import runpy, sys\n"
        "runpy.run_path('config/gunicorn.conf.py')\n"
        "print('prometheus_client' in sys.modules)",
        None,
    )
    assert out.strip() == "False"


def test_query_total_has_an_aborted_label(embedder):
    graph = graph_with([chunk(1)], FakeChat(), embedder)
    result = answer_question("Chi ha pari dignità sociale?", 3, graph=graph, collections=[])
    labels = {
        "found": str(result.found),
        "grounded": str(result.grounded),
        "truncated": "False",
    }
    assert sample("rag_query_total", aborted="False", **labels) >= 1
    assert sample("rag_query_total", aborted="True", **labels) == 0


def test_metrics_import_creates_a_missing_multiproc_dir(tmp_path):
    target = tmp_path / "not-yet"
    subprocess.run(
        [sys.executable, "-c", "import django; django.setup(); import config.metrics"],
        env={**os.environ, "PROMETHEUS_MULTIPROC_DIR": str(target), "DJANGO_DEBUG": "true"},
        check=True,
    )
    assert target.is_dir()
