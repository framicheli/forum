"""Load-test support commands: capped throwaway keys and the query-log run report."""

from __future__ import annotations

import json
import stat
from datetime import timedelta

import pytest
from django.core.management import CommandError, call_command
from django.utils import timezone

from accounts.models import ApiKey, AuditEvent, hash_key
from query.management.commands.loadtest_report import build_report, percentile
from query.models import QueryLog

pytestmark = pytest.mark.django_db


def test_keys_split_the_total_budget_and_file_is_private(tmp_path, collections, capsys):
    out = tmp_path / "keys.txt"
    call_command(
        "loadtest_keys", "create", "--count", "4", "--read", "codici,commentari",
        "--total-token-budget", "1000", "--out", str(out),
    )  # fmt: skip
    keys = out.read_text().split()
    assert len(keys) == 4 and len(set(keys)) == 4
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    rows = ApiKey.objects.filter(name__startswith="loadtest-")
    assert {r.key_hash for r in rows} == {hash_key(k) for k in keys}
    assert {r.daily_token_budget for r in rows} == {250}
    assert all(
        sorted(r.read_collections.values_list("slug", flat=True)) == ["codici", "commentari"]
        and not r.write_collections.exists()
        for r in rows
    )
    assert AuditEvent.objects.get(action="loadtest.keys_create").metadata["count"] == 4
    for key in keys:  # never in the audit trail
        assert key not in json.dumps(list(AuditEvent.objects.values("metadata")))

    with pytest.raises(CommandError, match="revoke"):  # one run at a time
        call_command(
            "loadtest_keys", "create", "--read", "codici", "--total-token-budget", "100",
            "--out", str(out),
        )  # fmt: skip

    call_command("loadtest_keys", "revoke")
    assert not ApiKey.objects.filter(name__startswith="loadtest-", is_active=True).exists()


def test_keys_validate_input(tmp_path, collections):
    out = str(tmp_path / "k")
    with pytest.raises(CommandError, match="Unknown collections"):
        call_command(
            "loadtest_keys", "create", "--read", "nope", "--total-token-budget", "100",
            "--out", out,
        )  # fmt: skip
    with pytest.raises(CommandError, match="--count"):
        call_command(
            "loadtest_keys", "create", "--count", "5", "--read", "codici",
            "--total-token-budget", "4", "--out", out,
        )  # fmt: skip


def test_percentile_nearest_rank():
    assert percentile([], 95) is None
    assert percentile([5.0], 99) == 5.0
    values = [float(v) for v in range(1, 101)]
    assert (percentile(values, 50), percentile(values, 95), percentile(values, 100)) == (
        50.0,
        95.0,
        100.0,
    )


def _log(request_id: str, key_hash: str, **extra) -> QueryLog:
    defaults = dict(
        question="q", answer="a", found=True, grounded=True, truncated=False,
        input_tokens=1000, output_tokens=200, latency_ms=1000.0,
        timings_ms={"embed": 50, "retrieve": 100, "generate": 800},
        model_usage=[
            {"operation": "generate", "model": "primary", "input_tokens": 1000,
             "output_tokens": 200, "estimated": False},
        ],
    )  # fmt: skip
    return QueryLog.objects.create(request_id=request_id, key_hash=key_hash, **(defaults | extra))


def test_report_covers_only_load_test_keys_and_prices_each_call(settings, make_api_key, capsys):
    settings.LLM_PRICES_USD_PER_MTOK = {"primary": (1.0, 5.0), "fallback": (0.5, 1.0)}
    load = ApiKey.objects.create(name="loadtest-abc-000", prefix="rag-lt-x", key_hash="a" * 64)
    other = make_api_key("someone-else")
    since = timezone.now() - timedelta(minutes=1)
    _log("ok", load.key_hash)
    _log("refused", load.key_hash, found=False, grounded=False, latency_ms=200.0)
    _log("policy", load.key_hash, found=False, grounded=False, policy_refused=True,
         generation_attempts=2)  # fmt: skip
    _log(
        "fallback", load.key_hash, latency_ms=3000.0,
        model_usage=[{"operation": "generate", "model": "fallback", "input_tokens": 1000,
                      "output_tokens": 200, "estimated": False}],
    )  # fmt: skip
    _log("not-mine", other.key_hash, latency_ms=99999.0)

    call_command("loadtest_report", "--since", since.isoformat(), "--json")
    report = json.loads(capsys.readouterr().out)
    assert report["queries"] == 4
    assert report["latency_ms"]["total"]["max"] == 3000.0
    assert report["latency_ms"]["generate"]["p50"] == 800
    assert report["rates"]["answered"] == 0.5
    assert report["rates"]["refused"] == 0.25
    assert report["rates"]["policy_refused"] == 0.25
    assert report["rates"]["retried"] == 0.25
    assert report["generate_calls_by_model"] == {"primary": 3, "fallback": 1}
    # 3 x (1000*1 + 200*5)/1e6 + (1000*0.5 + 200*1)/1e6
    assert report["cost_usd"]["total"] == pytest.approx(0.0067)
    assert report["cost_usd"]["priced"] is True
    assert report["successful_answers"] == 2
    assert report["cost_usd"]["per_answer_mean"] == pytest.approx(0.0067 / 2)

    call_command("loadtest_report", "--since", since.isoformat())
    table = capsys.readouterr().out
    assert "4 queries" in table and "generate" in table and "UNPRICED" not in table


def test_report_does_not_price_incomplete_answers_as_successes(settings):
    settings.LLM_PRICES_USD_PER_MTOK = {"primary": (1.0, 5.0)}
    now = timezone.now()
    logs = [_log("cut", "", truncated=True), _log("aborted", "", found=False, aborted=True)]
    report = build_report(logs, now - timedelta(seconds=10), now)
    assert report["rates"]["aborted"] == 0.5
    assert report["rates"]["refused"] == 0
    assert report["successful_answers"] == 0
    assert report["cost_usd"]["total"] == pytest.approx(0.004)
    assert report["cost_usd"]["per_answer_mean"] is None


@pytest.mark.parametrize("usage", [[], [{"model": ""}], [{"model": "unknown"}]])
def test_report_with_missing_prices_or_usage_has_no_answer_cost(settings, usage):
    settings.LLM_PRICES_USD_PER_MTOK = {"primary": (1.0, 5.0)}
    now = timezone.now()
    report = build_report([_log("x", "", model_usage=usage)], now - timedelta(seconds=10), now)
    assert report["cost_usd"]["priced"] is False
    assert report["cost_usd"]["per_answer_mean"] is None


def test_report_flags_unpriced_models_and_rejects_bad_windows(settings):
    settings.LLM_PRICES_USD_PER_MTOK = {}
    now = timezone.now()
    report = build_report([_log("x", "")], since=now - timedelta(seconds=10), until=now)
    assert report["cost_usd"]["priced"] is False
    empty = build_report([], since=now - timedelta(seconds=1), until=now)
    assert empty["rates"]["answered"] is None
    with pytest.raises(CommandError, match="after"):
        call_command("loadtest_report", "--since", now.isoformat(), "--until", now.isoformat())
    with pytest.raises(CommandError, match="bad time"):
        call_command("loadtest_report", "--since", "yesterday")
