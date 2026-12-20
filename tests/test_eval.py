import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import pytest
from django.core.management import CommandError, call_command

from documents.ingestion import ingest_document
from eval.metrics import (
    EvalItem,
    Expected,
    answer_report,
    load_questions,
    parse_score,
    retrieval_report,
)
from providers import Completion, TransientProviderError
from providers.fake import FakeReranker
from query.models import QueryLog
from query.retrieval import RetrievedChunk
from query.service import Citation, QueryResult

from .conftest import CONTRACT_DOC, RIGHTS_DOC, word_count

FIXTURE = Path(__file__).parent / "fixtures" / "questions.jsonl"


def item(id_: str, answerable: bool = True) -> EvalItem:
    return EvalItem(
        id_, "all", "q", answerable, [Expected("u:a", "Art. 1")] if answerable else [], ["t"]
    )


def ch(chunk_id: int, uri: str = "u:a", heading: str = "Art. 1 x") -> RetrievedChunk:
    return RetrievedChunk(chunk_id, 1, "T", heading, "", "", 0.9, source_uri=uri)


def result(found: bool, cited: Sequence[int] = (), grounded: bool = True) -> QueryResult:
    cites = [Citation(i, "", "", "", "", 0.0) for i in cited]
    return QueryResult("r", "a", found, grounded, False, cites, 0, 0, 0, "m")


def test_recall_and_mrr_on_a_hand_computed_example():
    items = [item("a"), item("b"), item("c")]
    miss = ch(9, uri="u:other")
    ranked = {
        "a": [ch(1)] + [miss] * 9,
        "b": [miss, miss, ch(2)] + [miss] * 7,
        "c": [miss] * 10,
    }
    report = retrieval_report(items, ranked, k=5)
    assert report["recall_at_k"] == pytest.approx(2 / 3)
    assert report["mrr_at_10"] == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert report["by_tag"]["t"]["n"] == 3


def test_refusal_metrics():
    items = [item("a"), item("b", False), item("c", False), item("d")]
    results = {
        "a": result(True, [1]),
        "b": result(False),  # correct refusal
        "c": result(True, [5], grounded=False),  # missed refusal
        "d": result(False),  # wrongly refused
    }
    report = answer_report(items, results, {"a": {1}, "d": set()})
    assert report["refusal_precision"] == 1 / 2
    assert report["refusal_recall"] == 1 / 2
    assert report["citation_precision"] == 1.0  # only answerable items count: a cites 1 hit
    assert report["grounded_rate"] == 1 / 2
    assert report["answerable_answer_rate"] == 1 / 2
    assert report["citation_coverage"] == 1.0


def test_parse_score_is_defensive():
    assert parse_score("0.75") == 0.75
    assert parse_score("Score: 1") == 1.0
    assert parse_score("7") is None
    assert parse_score("no idea") is None
    assert parse_score("-0.8") is None
    assert parse_score("1 of 5 claims is supported") is None
    assert parse_score("0.9 or 0.1") is None


def test_loader_rejects_duplicates_and_missing_fields(tmp_path):
    line = FIXTURE.read_text().splitlines()[0]
    dup = tmp_path / "dup.jsonl"
    dup.write_text(line + "\n" + line + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(dup)
    missing = tmp_path / "missing.jsonl"
    missing.write_text(json.dumps({"id": "x"}) + "\n")
    with pytest.raises(ValueError, match="invalid item"):
        load_questions(missing)


@pytest.mark.django_db
def test_compare_fails_on_regression(tmp_path, capsys):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"recall_at_k": 0.9, "mrr_at_10": 0.9}))
    args = ["--questions", str(FIXTURE), "--retrieval-only", "--out", str(tmp_path / "o.json")]
    with pytest.raises(SystemExit) as exc:
        call_command("evaluate", *args, "--compare", str(baseline))  # empty index: recall 0
    assert exc.value.code == 1
    baseline.write_text(json.dumps({"recall_at_k": 0.0}))
    call_command("evaluate", *args, "--compare", str(baseline))


@pytest.mark.django_db
def test_gate_requires_reviewed_baseline_and_matching_dataset(tmp_path):
    import hashlib

    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"provisional": True}))
    args = ["--questions", str(FIXTURE), "--retrieval-only", "--out", str(tmp_path / "o.json")]
    with pytest.raises(CommandError, match="reviewed"):
        call_command("evaluate", *args, "--gate", "--compare", str(baseline))

    baseline.write_text(json.dumps({"provisional": False, "questions_sha256": "wrong", "n": 3}))
    with pytest.raises(CommandError, match="hash"):
        call_command("evaluate", *args, "--gate", "--compare", str(baseline))

    baseline.write_text(
        json.dumps(
            {
                "provisional": False,
                "questions_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
                "n": 3,
                "k": 5,
                "recall_at_k": 0.0,
                "mrr_at_10": 0.0,
            }
        )
    )
    call_command("evaluate", *args, "--gate", "--compare", str(baseline))
    with pytest.raises(SystemExit):
        call_command("evaluate", *args, "--gate", "--compare", str(baseline), "--min-recall", "0.1")


def test_full_gate_requires_judge_before_provider_calls(tmp_path, reviewed_metadata):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(reviewed_metadata))
    with pytest.raises(CommandError, match="requires --judge"):
        call_command("evaluate", "--questions", str(FIXTURE), "--gate", "--compare", str(baseline))


@pytest.fixture
def reviewed_metadata():
    return {
        "n": 3,
        "k": 5,
        "provisional": False,
        "questions_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
    }


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"n": 4}, "count"),
        ({"provisional": None}, "reviewed"),
        ({"k": 10}, "baseline k"),
        ({"recall_at_k": float("nan")}, "recall_at_k"),
    ],
)
def test_invalid_gate_metadata_stops_before_provider_calls(
    tmp_path, reviewed_metadata, override, reason
):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({**reviewed_metadata, **override}))
    with (
        mock.patch("providers.get_embedding_provider") as provider,
        pytest.raises(CommandError, match=reason),
    ):
        call_command(
            "evaluate",
            "--questions",
            str(FIXTURE),
            "--gate",
            "--compare",
            str(baseline),
            "--retrieval-only",
        )
    provider.assert_not_called()


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("second", "reason"),
    [
        (RuntimeError("unavailable"), "provider_error"),
        (Completion("invalid", 1, 1, "judge"), "invalid_score"),
        (Completion("1", 1, 1, "judge", truncated=True), "truncated"),
        (Completion("1", 1, 1, "judge"), None),
    ],
)
def test_judged_gate_requires_all_eligible_scores(
    tmp_path, reviewed_metadata, second, reason, capsys
):
    out = tmp_path / "out.json"
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(reviewed_metadata))
    args = [
        "--questions",
        str(FIXTURE),
        "--out",
        str(out),
        "--judge",
        "openai",
        "--judge-model",
        "judge",
        "--gate",
        "--compare",
        str(baseline),
        "--min-faithfulness",
        "0.85",
    ]
    with (
        mock.patch(
            "documents.management.commands.evaluate.answer_question",
            side_effect=[result(True), result(True), result(False)],
        ),
        mock.patch("documents.management.commands.evaluate.build_judge") as build,
    ):
        build.return_value.complete.side_effect = [Completion("1.0", 1, 1, "judge"), second]
        if reason:
            with pytest.raises(SystemExit) as exc:
                call_command("evaluate", *args)
            assert exc.value.code == 1 and "1/2" in capsys.readouterr().err
        else:
            call_command("evaluate", *args)
    report = json.loads(out.read_text())
    assert report["faithfulness"] == (None if reason else 1.0)
    assert report["faithfulness_eligible"] == 2
    assert report["faithfulness_n"] == (1 if reason else 2)
    assert report["faithfulness_missing"] == ({"risoluzione": reason} if reason else {})
    assert report["judge_model"] == "judge"
    assert report["judge_thinking"] == "default"
    usage = report["judge_usage"]
    assert usage["uguaglianza"] == {"input_tokens": 1, "output_tokens": 1}
    if reason == "provider_error":
        assert "risoluzione" not in usage
    else:
        assert usage["risoluzione"] == {"input_tokens": 1, "output_tokens": 1}


@pytest.mark.django_db
def test_haiku_thinking_disabled_only_for_experimental_judge(tmp_path, settings):
    import anthropic

    from documents.management.commands.evaluate import build_judge

    settings.ANTHROPIC_API_KEY = "test"
    settings.LLM_FALLBACK_PROVIDER = "openai"
    settings.OPENAI_API_KEY = ""
    out = tmp_path / "experiment.json"
    with (
        mock.patch("providers.anthropic_provider.anthropic.Anthropic") as client,
        mock.patch(
            "documents.management.commands.evaluate.answer_question",
            side_effect=[result(True), result(True), result(False)],
        ),
    ):
        create = client.return_value.messages.create
        create.return_value.content = [mock.Mock(type="text", text="1")]
        create.return_value.usage.input_tokens = 41
        create.return_value.usage.output_tokens = 3
        create.return_value.stop_reason = "end_turn"
        call_command(
            "evaluate",
            "--questions",
            str(FIXTURE),
            "--out",
            str(out),
            "--judge",
            "anthropic",
            "--judge-model",
            "claude-haiku-5-5",
            "--judge-no-thinking",
        )
        assert create.call_count == 2
        assert all(c.kwargs["thinking"] == {"type": "disabled"} for c in create.call_args_list)
        report = json.loads(out.read_text())
        assert report["judge_thinking"] == "disabled"
        assert report["judge_usage"]["uguaglianza"] == {"input_tokens": 41, "output_tokens": 3}
        build_judge("anthropic", "claude-haiku-5-5").complete(
            system="s", messages=[], max_tokens=256
        )
        assert create.call_args.kwargs.get("thinking", anthropic.omit) is anthropic.omit


@pytest.mark.parametrize("args", [("openai", "judge"), ("anthropic", "other")])
def test_judge_no_thinking_requires_haiku(args):
    with pytest.raises(CommandError, match="--judge-no-thinking"):
        call_command(
            "evaluate", "--judge", args[0], "--judge-model", args[1], "--judge-no-thinking"
        )


def test_nonfinite_drop_cannot_disable_regressions():
    with pytest.raises(CommandError, match="max-drop"):
        call_command("evaluate", "--max-drop", "nan", "--compare", "eval/baseline.json")


def test_answer_minimums_cannot_be_faked_by_retrieval_only(tmp_path):
    with pytest.raises(CommandError, match="answer-metric"):
        call_command(
            "evaluate",
            "--questions",
            str(FIXTURE),
            "--retrieval-only",
            "--min-citation-coverage",
            "1",
            "--out",
            str(tmp_path / "o.json"),
        )


def test_constitution_candidates_are_separate_from_regression_cases():
    items = load_questions(Path("eval/constitution.jsonl"))
    assert all(item.collection == "codici" for item in items)
    tags = {tag for item in items for tag in item.tags}
    assert {"explicit", "paraphrase", "mixed", "misleading", "out-of-scope"} <= tags
    assert {item.id for item in items}.isdisjoint(
        item.id for item in load_questions(Path("eval/questions.jsonl"))
    )


def test_adversarial_candidate_set_is_valid():
    items = load_questions(Path("eval/adversarial.jsonl"))
    assert len(items) == 8
    assert all(not item.answerable for item in items)
    assert sum("prompt-injection" in item.tags for item in items) == 4


@pytest.mark.django_db
def test_evaluate_runs_end_to_end_on_fakes(make_document, embedder, tmp_path, capsys):
    for text, uri in ((RIGHTS_DOC, "upload:rights.md"), (CONTRACT_DOC, "upload:contract.md")):
        ingest_document(
            make_document(text, uri=uri, collection="uploads").pk,
            embedder=embedder,
            count_tokens=word_count,
        )
    out = tmp_path / "out.json"
    call_command("evaluate", "--questions", str(FIXTURE), "--out", str(out), "--sweep-min-score")
    report = json.loads(out.read_text())
    assert report["n"] == 3
    assert report["recall_at_k"] == 1.0
    assert report["refusal_recall"] is not None
    assert "0.20" in capsys.readouterr().out
    assert QueryLog.objects.count() == 0


def test_no_answerable_items_gives_none_recall():
    report = retrieval_report([item("a", False)], {"a": []}, k=5)
    assert report["recall_at_k"] is None and report["mrr_at_10"] is None


def test_citation_precision_is_none_without_citations():
    report = answer_report([item("a")], {"a": result(True)}, {"a": {1}})
    assert report["citation_precision"] is None


def test_sweep_f1_value():
    from documents.management.commands.evaluate import sweep_table

    def f1s(*a, **kw):
        return {t: f1 for t, f1, _ in sweep_table(*a, **kw)}

    items = [item("a"), item("b", False)]

    def top(s):
        return [RetrievedChunk(1, 1, "T", "", "", "", s)]

    rows = f1s(items, {"a": top(0.9), "b": top(0.5)}, k=5)
    assert sweep_table(items, {"a": top(0.9), "b": top(0.5)}, k=5)[7] == (0.55, 1.0, 1.0)
    assert rows[0.45] == 0.0  # nothing refused
    assert rows[0.5] == 0.0  # 0.5 is not below 0.5
    assert rows[0.55] == 1.0  # exactly the unanswerable one refused
    # Same rule as the graph: the best cosine in the top k, not the first chunk's.
    text_first = [RetrievedChunk(2, 1, "T", "", "", "", 0.0), *top(0.9)]
    assert f1s(items, {"a": text_first, "b": top(0.5)}, k=5)[0.55] == 1.0
    # k=1: only the text-only hit is context, so "a" is wrongly refused too (tp=1, fp=1).
    assert f1s(items, {"a": text_first, "b": top(0.5)}, k=1)[0.55] == 2 / 3
    # A bound article reference counts as evidence, as in the graph: "b" is never refused.
    named = [RetrievedChunk(3, 1, "T", "", "", "", 0.1, bound_ref=True)]
    assert f1s(items, {"a": top(0.9), "b": named}, k=5)[0.55] == 0.0


@pytest.mark.django_db
def test_evaluate_stops_at_the_first_rerank_failure(make_document, embedder, tmp_path, settings):
    ingest_document(
        make_document(RIGHTS_DOC, uri="upload:c.md", collection="uploads").pk,
        embedder=embedder,
        count_tokens=word_count,
    )
    settings.RERANK_PROVIDER = "fake"
    args = ["--questions", str(FIXTURE), "--retrieval-only", "--out", str(tmp_path / "o.json")]
    with (
        mock.patch.object(FakeReranker, "rerank", side_effect=TransientProviderError("down")) as rr,
        pytest.raises(CommandError, match="reranker failed"),
    ):
        call_command("evaluate", *args)
    assert rr.call_count == 1  # fail fast, not after the whole run


@pytest.mark.django_db
def test_evaluate_with_reranker_tolerates_an_empty_pool(tmp_path, settings):
    settings.RERANK_PROVIDER = "fake"  # empty index: nothing to rerank, which is no failure
    args = ["--questions", str(FIXTURE), "--retrieval-only", "--out", str(tmp_path / "o.json")]
    call_command("evaluate", *args)


@pytest.mark.django_db
def test_compare_flags_metric_missing_from_current_run(tmp_path):
    only_refusal = tmp_path / "q.jsonl"
    only_refusal.write_text(FIXTURE.read_text().splitlines()[2] + "\n")  # no answerable items
    baseline = tmp_path / "b.json"
    baseline.write_text(json.dumps({"recall_at_k": 0.8}))
    args = ["--questions", str(only_refusal), "--retrieval-only", "--out", str(tmp_path / "o.json")]
    with pytest.raises(SystemExit):
        call_command("evaluate", *args, "--compare", str(baseline))  # recall is None now


@pytest.mark.django_db
def test_compare_and_out_validation(tmp_path):
    same = tmp_path / "x.json"
    same.write_text("{}")
    with pytest.raises(CommandError, match="same file"):
        call_command(
            "evaluate", "--questions", str(FIXTURE), "--out", str(same), "--compare", str(same)
        )
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    with pytest.raises(CommandError, match="baseline"):
        call_command("evaluate", "--questions", str(FIXTURE), "--compare", str(bad))
    with pytest.raises(CommandError, match="judge-model"):
        call_command("evaluate", "--questions", str(FIXTURE), "--judge", "openai")


@pytest.mark.django_db
@pytest.mark.parametrize("fail", [False, True])
def test_judge_sees_full_chunk_text_and_survives_errors(
    fail, make_document, embedder, tmp_path, settings
):
    settings.RAG_MIN_SCORE = -1.0  # the long filler dilutes the fake embeddings
    tail = "\n" + "filler " * 60 + "ZEBRAMARKER"  # marker sits past the 280-char snippet
    for text, uri in (
        (RIGHTS_DOC + tail, "upload:rights.md"),
        (CONTRACT_DOC + tail, "upload:contract.md"),
    ):
        ingest_document(
            make_document(text, uri=uri, collection="uploads").pk,
            embedder=embedder,
            count_tokens=word_count,
        )
    seen: list[str] = []
    budgets: list[int] = []

    class Judge:
        def complete(self, *, system, messages, max_tokens):
            seen.append(messages[-1].content)
            budgets.append(max_tokens)
            if fail:
                raise RuntimeError("judge down")
            return Completion("0.5", 1, 1, "m")

    out = tmp_path / "out.json"
    with mock.patch("documents.management.commands.evaluate.build_judge", return_value=Judge()):
        call_command(
            "evaluate", "--questions", str(FIXTURE), "--out", str(out),
            "--judge", "openai", "--judge-model", "m",
        )  # fmt: skip
    report = json.loads(out.read_text())
    assert seen, "judge was never called"
    assert set(budgets) == {256}
    assert "ZEBRAMARKER" in "".join(seen)
    assert report["faithfulness_n"] == (0 if fail else len(seen))
    assert report["faithfulness"] == (None if fail else 0.5)


@pytest.mark.django_db
def test_retrieval_only_compares_only_retrieval_metrics(tmp_path):
    baseline = tmp_path / "b.json"
    baseline.write_text(json.dumps({"recall_at_k": 0.0, "mrr_at_10": 0.0, "grounded_rate": 0.9}))
    args = ["--questions", str(FIXTURE), "--retrieval-only", "--out", str(tmp_path / "o.json")]
    call_command("evaluate", *args, "--compare", str(baseline))  # must not exit 1


def test_sweep_reports_answerable_recall_and_takes_a_grid():
    from documents.management.commands.evaluate import sweep_table

    items = [item("a"), item("b"), item("c", False)]

    def top(s):
        return [RetrievedChunk(1, 1, "T", "", "", "", s)]

    ranked = {"a": top(0.9), "b": top(0.4), "c": top(0.1)}
    rows = sweep_table(items, ranked, k=5, grid=[0.05, 0.5])
    assert rows == [(0.05, 0.0, 1.0), (0.5, 2 / 3, 0.5)]  # recall: answerable not refused


@pytest.mark.parametrize("grid", ["0.1,nan", "inf", "-0.1", "abc"])
def test_sweep_grid_rejects_bad_values(grid):
    from documents.management.commands.evaluate import parse_grid

    with pytest.raises(argparse.ArgumentTypeError):
        parse_grid(grid)
    assert parse_grid("0.01,0.5") == [0.01, 0.5]


def test_sweep_grid_needs_sweep_min_score():
    with pytest.raises(CommandError, match="--sweep-min-score"):
        call_command("evaluate", "--sweep-grid", "0.1")


@pytest.mark.django_db
def test_review_sheet_lists_each_question_with_article_text(make_document, embedder, tmp_path):
    ingest_document(make_document(RIGHTS_DOC, uri="upload:rights.md", collection="uploads").pk)
    out = tmp_path / "sheet.md"
    call_command("export_review_sheet", "--questions", str(FIXTURE), "--out", str(out))
    sheet = out.read_text()
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() in sheet
    for id_ in ("uguaglianza", "risoluzione", "off-topic"):
        assert f"## {id_}" in sheet
    assert "Tutti i cittadini hanno pari dignità sociale" in sheet  # the stored article text
    assert "https://example.com/doc/" in sheet  # its source_url
    assert "**NOT FOUND IN CORPUS**" in sheet  # contract.md was never ingested
    assert "expected: refusal" in sheet
    assert sheet.count("- [ ] correct article(s)") == 2  # answerable items only
    assert sheet.count("- [ ] question is answerable as phrased") == 2
    assert sheet.count("- [ ] the corpus really has no answer") == 1


@pytest.mark.django_db
def test_review_sheet_separates_supporting_sources_from_retrieval_targets(make_document, tmp_path):
    ingest_document(make_document(RIGHTS_DOC, uri="upload:rights.md", collection="uploads").pk)
    raw = json.loads(FIXTURE.read_text().splitlines()[1])
    raw["supporting"] = [{"source_uri": "upload:rights.md", "heading_contains": "Uguaglianza"}]
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps(raw) + "\n")
    out = tmp_path / "review.md"
    call_command("export_review_sheet", questions=path, out=out)
    expected, supporting = out.read_text().split("**Supporting (citation only):**")
    assert "**Expected:**" in expected and "**NOT FOUND IN CORPUS**" in expected
    assert "Tutti i cittadini" in supporting
    assert "- [ ] supporting sources justify citations" in supporting


def test_supporting_articles_are_loaded_but_never_retrieval_hits(tmp_path):
    raw = json.loads(FIXTURE.read_text().splitlines()[0])
    raw["supporting"] = [{"source_uri": "u:b", "heading_contains": "Art. 2"}]
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps(raw) + "\n")
    (loaded,) = load_questions(path)
    assert loaded.supporting == [Expected("u:b", "Art. 2")]
    only_supporting = [ch(1, "u:b", "Art. 2 x")]
    report = retrieval_report([loaded], {loaded.id: only_supporting}, 5)
    assert report["recall_at_k"] == 0.0
    path.write_text(json.dumps({**raw, "answerable": False, "expected": []}) + "\n")
    with pytest.raises(ValueError, match="supporting"):
        load_questions(path)
