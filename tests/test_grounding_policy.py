from __future__ import annotations

from dataclasses import replace

import pytest

from documents.models import Collection
from providers.fake import FakeChat
from query.models import QueryLog
from query.prompts import (
    NOT_FOUND,
    NOT_FOUND_ANSWER,
    POLICY_REFUSAL_ANSWER,
    parse_answer,
    strictly_grounded,
)
from query.service import QueryResult, answer_question, grounding_policy, stream_answer

from .test_query import chunk, graph_with


def scripted_chat(monkeypatch, *replies):
    texts = (text for text, _ in replies)
    flags = (truncated for _, truncated in replies)
    chat = FakeChat(reply=lambda *_: next(texts))
    original = chat._completion
    monkeypatch.setattr(
        chat, "_completion", lambda *args: replace(original(*args), truncated=next(flags))
    )
    return chat


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("policy", "cutoff", "reject"),
    [
        ("refuse", True, True),
        ("warn", True, False),
        ("refuse", False, False),
    ],
)
def test_completion_cutoff_policy(monkeypatch, embedder, collections, policy, cutoff, reject):
    collection = collections["codici"]
    collection.grounding_policy = policy
    text = "Rule [1]. Except when"
    chat = scripted_chat(monkeypatch, (text, cutoff))
    result = answer_question(
        "q?", 3, graph=graph_with([chunk(1)], chat, embedder), collections=[collection]
    )
    assert result.truncated == cutoff and not result.aborted
    assert result.generation_attempts == len(chat.calls) == 1
    assert result.policy_refused == reject
    if reject:
        assert not result.found and not result.grounded and not result.citations
        assert result.answer == POLICY_REFUSAL_ANSWER
    else:
        assert result.found and result.grounded and result.answer == text
        assert len(result.citations) == 1


@pytest.mark.django_db
@pytest.mark.parametrize("cutoff", [True, False])
def test_not_found_does_not_retry(monkeypatch, embedder, collections, cutoff):
    collection = collections["codici"]
    collection.grounding_policy = "retry"
    chat = scripted_chat(monkeypatch, (NOT_FOUND, cutoff))
    result = answer_question(
        "q?", 3, graph=graph_with([chunk(1)], chat, embedder), collections=[collection]
    )
    assert not result.found and not result.policy_refused
    assert result.generation_attempts == len(chat.calls) == 1
    assert result.truncated == cutoff


@pytest.mark.django_db
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("second", "accepted"),
    [
        (None, False),
        (("Supported [1].", False), True),
        (("Second [1]. But", True), False),
        (("Uncited.", False), False),
    ],
)
def test_cutoff_stream_and_retry(monkeypatch, embedder, collections, stream, second, accepted):
    collection = collections["codici"]
    collection.grounding_policy = "retry" if second else "refuse"
    replies = [("Discard [1]. Except", True)]
    if second:
        replies.append(second)
    chat = scripted_chat(monkeypatch, *replies)
    graph = graph_with([chunk(1)], chat, embedder)
    if stream:
        events = list(stream_answer("q?", 3, graph=graph, collections=[collection]))
        result = events[-1]
        assert isinstance(result, QueryResult)
        if accepted:
            assert "".join(str(delta) for delta in events[:-1]) == "Supported [1]."
        else:
            assert len(events) == 1  # Only the final refusal, no deltas.
    else:
        result = answer_question("q?", 3, graph=graph, collections=[collection])
    assert result.answer == ("Supported [1]." if accepted else POLICY_REFUSAL_ANSWER)
    assert result.found == result.grounded == bool(result.citations) == accepted
    assert result.policy_refused == (not accepted)
    assert result.truncated == replies[-1][1] and not result.aborted
    assert result.generation_attempts == len(chat.calls) == len(replies)
    assert [c.operation for c in result.calls] == ["generate", "generate_retry"][: len(replies)]
    log = QueryLog.objects.get()
    assert log.input_tokens == result.input_tokens == sum(c.input_tokens for c in result.calls)
    assert log.output_tokens == result.output_tokens == sum(c.output_tokens for c in result.calls)
    assert log.generation_attempts == result.generation_attempts
    assert log.truncated == result.truncated and log.policy_refused == result.policy_refused


def test_strict_grounding_requires_citations_in_every_paragraph_and_list_item():
    assert strictly_grounded(parse_answer("Supported [1].", 1))
    assert not strictly_grounded(parse_answer("Unsupported.", 1))
    assert not strictly_grounded(parse_answer("Intro.\n\nSupported [1].", 1))
    assert not strictly_grounded(parse_answer("- One [1]\n- Two", 1))
    assert strictly_grounded(parse_answer("- One [1]\n- Two [1]", 1))
    assert not strictly_grounded(parse_answer("Invalid [9].", 1))


@pytest.mark.django_db
def test_warn_preserves_ungounded_answers(embedder, collections):
    result = answer_question(
        "q?",
        3,
        graph=graph_with([chunk(1)], FakeChat(reply=lambda *_: "Uncited."), embedder),
        collections=[collections["uploads"]],
    )
    assert result.found and not result.grounded
    assert result.grounding_policy == "warn" and not result.policy_refused
    assert result.answer == "Uncited."


@pytest.mark.django_db
def test_refuse_replaces_uncited_answer_and_records_policy(embedder, collections):
    collections["codici"].grounding_policy = Collection.GroundingPolicy.REFUSE
    collections["codici"].save()
    result = answer_question(
        "q?",
        3,
        graph=graph_with([chunk(1)], FakeChat(reply=lambda *_: "Uncited."), embedder),
        collections=[collections["codici"]],
    )
    assert not result.found and not result.grounded and result.policy_refused
    assert result.answer == POLICY_REFUSAL_ANSWER and result.citations == []
    assert result.disclaimer == collections["codici"].disclaimer
    assert result.generation_attempts == 1
    log = QueryLog.objects.get()
    assert log.grounding_policy == "refuse" and log.policy_refused
    assert log.generation_attempts == 1


@pytest.mark.django_db
def test_refuse_rejects_partly_uncited_answer(embedder, collections):
    chat = FakeChat(reply=lambda *_: "Unsupported introduction.\n\nSupported detail [1].")
    result = answer_question(
        "q?",
        3,
        graph=graph_with([chunk(1)], chat, embedder),
        collections=[collections["codici"]],
    )
    assert result.policy_refused and not result.citations


@pytest.mark.django_db
def test_retry_regenerates_once_with_separate_usage(embedder, collections):
    collections["codici"].grounding_policy = Collection.GroundingPolicy.RETRY
    collections["codici"].save()
    replies = iter(["Uncited.", "Supported [1]."])
    chat = FakeChat(reply=lambda *_: next(replies))
    result = answer_question(
        "q?",
        3,
        graph=graph_with([chunk(1)], chat, embedder),
        collections=[collections["codici"]],
    )
    assert result.grounded and not result.policy_refused and result.answer == "Supported [1]."
    assert result.generation_attempts == 2 and len(chat.calls) == 2
    assert "previous answer" in chat.calls[1][0]
    assert [c.operation for c in result.calls] == ["generate", "generate_retry"]
    assert result.input_tokens == sum(c.input_tokens for c in result.calls)
    assert QueryLog.objects.get().generation_attempts == 2


@pytest.mark.django_db
def test_retry_then_refuses_without_a_third_call(embedder, collections):
    collections["codici"].grounding_policy = Collection.GroundingPolicy.RETRY
    collections["codici"].save()
    chat = FakeChat(reply=lambda *_: "Still uncited.")
    result = answer_question(
        "q?",
        3,
        graph=graph_with([chunk(1)], chat, embedder),
        collections=[collections["codici"]],
    )
    assert result.policy_refused and result.generation_attempts == 2
    assert len(chat.calls) == 2


@pytest.mark.django_db
def test_rejected_strict_stream_emits_no_answer_deltas(embedder, collections):
    chat = FakeChat(reply=lambda *_: "Secret unsupported answer.")
    events = list(
        stream_answer(
            "q?",
            3,
            graph=graph_with([chunk(1)], chat, embedder),
            collections=[collections["codici"]],
        )
    )
    assert len(events) == 1 and isinstance(events[0], QueryResult)
    assert events[0].policy_refused and events[0].answer == POLICY_REFUSAL_ANSWER


@pytest.mark.django_db
@pytest.mark.parametrize("policy", ["refuse", "retry"])
@pytest.mark.parametrize(
    ("raw", "expected"),
    [("Supported [1, 99].", "Supported [27]."), ("NOT_FOUND. Unsupported.", NOT_FOUND_ANSWER)],
)
def test_accepted_strict_stream_emits_only_validated_text(
    embedder, collections, policy, raw, expected
):
    collection = collections["codici"]
    collection.grounding_policy = policy
    chat = FakeChat(reply=lambda *_: raw)
    graph = graph_with([chunk(27)], chat, embedder)
    *deltas, result = stream_answer("q?", 3, graph=graph, collections=[collection])
    assert isinstance(result, QueryResult) and result.answer == expected
    assert len(chat.calls) == 1
    if expected == NOT_FOUND_ANSWER:
        assert not result.found and not deltas
    else:
        assert result.grounded and "".join(str(d) for d in deltas) == expected


def test_strictest_selected_collection_wins(db, collections):
    collections["codici"].grounding_policy = Collection.GroundingPolicy.REFUSE
    collections["codici"].save()
    collections["uploads"].grounding_policy = Collection.GroundingPolicy.RETRY
    collections["uploads"].save()
    assert grounding_policy([collections["codici"], collections["uploads"]]) == "retry"
    collections["uploads"].grounding_policy = Collection.GroundingPolicy.WARN
    assert grounding_policy([collections["codici"], collections["uploads"]]) == "refuse"
