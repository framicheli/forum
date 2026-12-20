"""The query pipeline as a LangGraph state machine.

[condense ->] embed_query -> retrieve (fused, reranked) -> (enough evidence?) -> generate -> END
                                                       \\-> refuse ----------> END
"""

from __future__ import annotations

import functools
import hashlib
import logging
import math
import operator
import re
import threading
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict, TypeGuard, cast

from django.conf import settings
from django.core.cache import cache
from django.db import connection
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from accounts.usage import TokenBudgetTracker
from documents.chunking import default_token_counter
from providers import ChatProvider, Completion, EmbeddingProvider, Message, ProviderError

from .prompts import (
    CONDENSE_PROMPT,
    GROUNDING_RETRY_SUFFIX,
    NOT_FOUND_ANSWER,
    POLICY_REFUSAL_ANSWER,
    SYSTEM_PROMPT,
    build_user_prompt,
    parse_answer,
    relabel_citations,
    strictly_grounded,
)
from .retrieval import RetrievedChunk
from .usage import ModelUsage, Operation

logger = logging.getLogger(__name__)


class RequestDeadlineExceeded(Exception):
    """The whole-query deadline elapsed before a complete answer was available."""


_LABEL = re.compile(r"^(domanda|question)\s*:\s*", re.IGNORECASE)

# (question, embedding, top_k, *, collection_ids) -> (chunks, reranked)
Ranker = Callable[..., tuple[list[RetrievedChunk], bool]]

GroundingPolicy = Literal["warn", "refuse", "retry"]  # Collection.GroundingPolicy values


class QueryState(TypedDict, total=False):
    question: str
    history: list[Message]  # prior turns, user-controlled: only ever sent as chat messages
    search_query: str  # what retrieval searches: the question, condensed when there is history
    top_k: int
    collection_ids: list[int]
    query_embedding: list[float]
    chunks: list[RetrievedChunk]
    reranked: bool  # the cross-encoder ordered `chunks`; the gate reads its scores
    top_score: float | None  # best cosine retrieved (unfiltered): logged and observed
    answer: str
    found: bool
    cited_ids: list[int]  # chunk ids
    grounded: bool
    grounding_policy: GroundingPolicy
    policy_refused: bool
    generation_attempts: int
    truncated: bool
    model: str
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
    usage: Annotated[list[ModelUsage], operator.add]
    usage_operation: Operation  # operation whose Completion is missing after an abort
    timings_ms: Annotated[dict[str, float], operator.or_]
    aborted: bool  # generate hit its deadline: finish as aborted, with estimated usage
    served: dict[str, str]  # the generate node records the serving model here once streaming starts
    cancel: threading.Event  # set by a streaming caller whose client left: stop generating
    budget_tracker: TokenBudgetTracker
    request_deadline: float  # monotonic timestamp across all graph nodes


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    min_score: float
    min_rerank_score: float
    max_output_tokens: int
    max_context_tokens: int
    temperature: float | None = None
    generation_deadline: float | None = None  # seconds for the whole generate node
    context_window_tokens: int | None = None  # input + reserved output; provider/model specific

    def threshold(self, reranked: bool) -> float:
        """The refusal threshold on gate_score's scale."""
        return self.min_rerank_score if reranked else self.min_score


# Aborted-usage estimates only. Actual context packing renders and counts the full prompt.
DOC_WRAPPER_TOKENS = 40


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def check_request_deadline(state: QueryState) -> None:
    if time.monotonic() >= state.get("request_deadline", math.inf):
        raise RequestDeadlineExceeded("query exceeded RAG_REQUEST_DEADLINE_SECONDS")


def gate_score(c: RetrievedChunk, reranked: bool) -> float:
    """The score the refusal gate reads: the reranker's when it ordered the chunks, else cosine.

    Compare it with PipelineConfig.threshold(reranked): the two scales differ.
    """
    return (c.rerank_score or 0.0) if reranked else c.score


def evidence_score(context: list[RetrievedChunk], reranked: bool) -> float | None:
    """Best gate score among the evidence; the refusal gate (and eval's sweep) compare it.

    Not the first chunk's score: after fusion a text-only hit (score 0.0) can rank first.
    """
    return max((gate_score(c, reranked) for c in context), default=None)


def has_evidence(context: list[RetrievedChunk], threshold: float, reranked: bool) -> bool:
    """The refusal rule, shared by the graph and eval's sweep.

    A bound article reference ("art. 1453 c.c.") is evidence whatever its score: the user named
    it. Otherwise the best gate score must reach the threshold. Text-only hits (score 0.0, no
    reranker) cannot clear a calibrated threshold, so they refuse too: fail closed, rather
    than answer on a score that means nothing.
    """
    if any(c.bound_ref for c in context):
        return True
    top = evidence_score(context, reranked)
    return top is not None and top >= threshold


def with_final_user(history: list[Message], content: str) -> list[Message]:
    """history + a final user turn; merged into the last turn if that is already the user's.

    The history is normalized upstream (user-first, alternating), so this keeps it so.
    """
    if history and history[-1].role == "user":
        return [*history[:-1], Message("user", f"{history[-1].content}\n\n{content}")]
    return [*history, Message("user", content)]


def clean_search_query(text: str) -> str:
    """One line, without a leading "Question:"/"Domanda:" label."""
    return _LABEL.sub("", " ".join(text.split()), count=1)


def history_tokens(state: QueryState) -> int:
    count = default_token_counter()
    return sum(count(m.content) for m in state.get("history", []))


# Conservative allowance for role/message envelopes not present in the raw content strings.
MESSAGE_WRAPPER_TOKENS = 8


def count_tokens_for_messages(system: str, messages: list[Message]) -> int:
    count = default_token_counter()
    return (
        count(system)
        + MESSAGE_WRAPPER_TOKENS
        + sum(count(m.content) + MESSAGE_WRAPPER_TOKENS for m in messages)
    )


def _pack(
    chunks: list[RetrievedChunk],
    config: PipelineConfig,
    reranked: bool,
    question: str,
    history: list[Message],
) -> list[RetrievedChunk]:
    """Rank-ordered chunks whose *actual rendered prompt* fits the input budget.

    The budget includes system/question/history text, titles, heading paths and wrappers, not
    just chunk bodies. Output tokens are reserved from the model context window. If nothing fits,
    the graph refuses rather than sending an over-limit request to the provider.
    """
    input_budget = config.max_context_tokens
    if config.context_window_tokens is not None:
        input_budget = min(input_budget, config.context_window_tokens - config.max_output_tokens)
    packed: list[RetrievedChunk] = []
    threshold = config.threshold(reranked)
    for c in chunks:
        score = gate_score(c, reranked)
        if not c.bound_ref and (reranked or score != 0.0) and score < threshold:
            continue
        messages = with_final_user(history, build_user_prompt(question, [*packed, c]))
        if count_tokens_for_messages(SYSTEM_PROMPT, messages) > input_budget:
            # Keep the highest-ranked prefix instead of filling around an oversized chunk.
            break
        packed.append(c)
    return packed


def _validated_answer(
    text: str, chunk_ids: list[int], *, strict: bool, incomplete: bool
) -> QueryState:
    parsed = parse_answer(text, len(chunk_ids))
    if strict and parsed.found and (incomplete or not strictly_grounded(parsed)):
        return {
            "answer": POLICY_REFUSAL_ANSWER,
            "found": False,
            "grounded": False,
            "policy_refused": True,
            "cited_ids": [],
        }
    return {
        "answer": relabel_citations(parsed.text, chunk_ids),
        "found": parsed.found,
        "grounded": parsed.grounded,
        "policy_refused": False,
        "cited_ids": [chunk_ids[i - 1] for i in parsed.cited_ids],
    }


def _valid_vector(value: object, dim: int) -> TypeGuard[list[float]]:
    """A list of exactly `dim` finite, non-bool numbers. Total: never raises."""
    try:
        return (
            isinstance(value, list)
            and len(value) == dim
            and all(
                isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)
                for x in value
            )
        )
    except (TypeError, ValueError, OverflowError):
        return False


def _embed_cached(embedder: EmbeddingProvider, text: str) -> list[float]:
    """embed_query through the Django cache, keyed on the exact text sent to the provider.

    Fails open: a cache error is logged and the embedding is computed as usual.
    """
    ttl = settings.RAG_EMBED_CACHE_SECONDS
    if ttl <= 0:
        return embedder.embed_query(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    key = f"qemb:{embedder.name}:{embedder.model}:{embedder.dim}:{digest}"
    try:
        hit = cache.get(key)
    except Exception:
        logger.warning("embedding cache read failed", exc_info=True)
        hit = None
    if hit is not None:
        if _valid_vector(hit, embedder.dim):
            return hit
        logger.warning("embedding cache entry is malformed; recomputing")
    vector = embedder.embed_query(text)
    try:
        cache.set(key, list(vector), ttl)
    except Exception:
        logger.warning("embedding cache write failed", exc_info=True)
    return vector


def closes_fresh_connection[F: Callable[..., Any]](node: F) -> F:
    """Release connections opened on LangGraph executor threads, not the request's connection."""

    @functools.wraps(node)  # LangGraph inspects the signature (config/writer parameters)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        fresh = connection.connection is None
        try:
            return node(*args, **kwargs)
        finally:
            if fresh and not connection.in_atomic_block:
                connection.close()

    return cast(F, wrapped)


def build_query_graph(
    *,
    chat: ChatProvider,
    embedder: EmbeddingProvider,
    ranker: Ranker,
    config: PipelineConfig,
) -> Any:
    def condense(state: QueryState) -> QueryState:
        check_request_deadline(state)
        start = time.perf_counter()
        update: QueryState = {}
        messages = with_final_user(state["history"], state["question"])
        if tracker := state.get("budget_tracker"):
            closes_fresh_connection(tracker.reserve)(  # not held through generation
                "condense",
                input_tokens=count_tokens_for_messages(CONDENSE_PROMPT, messages),
                max_output_tokens=120,
            )
        try:
            completion = chat.complete(
                system=CONDENSE_PROMPT,
                messages=messages,
                max_tokens=120,
            )
        except ProviderError as exc:
            logger.warning("condense failed, searching the raw question: %r", exc)
        else:
            if tracker := state.get("budget_tracker"):
                tracker.record(
                    ModelUsage(
                        "condense",
                        completion.model,
                        completion.input_tokens,
                        completion.output_tokens,
                    )
                )
            update = {
                "search_query": clean_search_query(completion.text) or state["question"],
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
                "model": completion.model,  # generate overwrites it; a refusal keeps this one
                "usage": [
                    ModelUsage(
                        "condense",
                        completion.model,
                        completion.input_tokens,
                        completion.output_tokens,
                    )
                ],
            }
        return {**update, "timings_ms": {"condense": _elapsed_ms(start)}}

    def embed_query(state: QueryState) -> QueryState:
        check_request_deadline(state)
        start = time.perf_counter()
        vector = _embed_cached(embedder, state["search_query"])
        return {"query_embedding": vector, "timings_ms": {"embed": _elapsed_ms(start)}}

    def retrieve(state: QueryState) -> QueryState:
        check_request_deadline(state)
        start = time.perf_counter()
        chunks, reranked = ranker(
            state["search_query"],
            state["query_embedding"],
            state["top_k"],
            collection_ids=state["collection_ids"],
        )
        check_request_deadline(state)
        return {
            "chunks": chunks,
            "reranked": reranked,
            "top_score": evidence_score(chunks, reranked=False),  # cosine: one scale for metrics
            "timings_ms": {"retrieve": _elapsed_ms(start)},
        }

    def gate(state: QueryState) -> Literal["generate", "refuse"]:
        check_request_deadline(state)
        reranked = state.get("reranked", False)
        context = _pack(
            state.get("chunks", []),
            config,
            reranked,
            state["question"],
            state.get("history", []),
        )
        return (
            "generate" if has_evidence(context, config.threshold(reranked), reranked) else "refuse"
        )

    def refuse(state: QueryState) -> QueryState:
        return {
            "answer": NOT_FOUND_ANSWER,
            "found": False,
            "grounded": False,
            "truncated": False,
            "cited_ids": [],
        }

    def generate(state: QueryState) -> QueryState:
        check_request_deadline(state)
        start = time.perf_counter()
        chunks = _pack(
            state["chunks"],
            config,
            state.get("reranked", False),
            state["question"],
            state.get("history", []),
        )
        messages = with_final_user(
            state.get("history", []), build_user_prompt(state["question"], chunks)
        )
        write = get_stream_writer()  # a no-op unless the caller streams "custom"
        cancel = state.get("cancel")
        served = state.get("served")
        policy = state.get("grounding_policy", "warn")
        strict = policy in ("refuse", "retry")
        limit = config.generation_deadline
        deadline = None if limit is None else start + limit
        if request_deadline := state.get("request_deadline"):
            deadline = min(deadline, request_deadline) if deadline else request_deadline
        chunk_ids = [c.chunk_id for c in chunks]

        def attempt(operation: Operation, system_suffix: str = "") -> QueryState:
            system = SYSTEM_PROMPT + system_suffix
            if tracker := state.get("budget_tracker"):
                closes_fresh_connection(tracker.reserve)(  # not held through generation
                    operation,
                    input_tokens=count_tokens_for_messages(system, messages),
                    max_output_tokens=config.max_output_tokens,
                )
            completion: Completion | None = None
            parts: list[str] = []
            # Strict answers are buffered: an answer rejected after generation must never already
            # have escaped as SSE deltas. This deliberately trades time-to-first-token for safety.
            with closing(
                chat.stream(
                    system=system,
                    messages=messages,
                    max_tokens=config.max_output_tokens,
                    temperature=config.temperature,
                )
            ) as items:  # closing early closes the provider's HTTP response
                for item in items:
                    if served is not None:
                        served["model"] = getattr(chat, "served_model", chat.model)
                    if cancel is not None and cancel.is_set():
                        # The caller estimates usage itself; nothing reads this node's output.
                        return {}
                    if isinstance(item, Completion):
                        completion = item
                    else:
                        parts.append(item)
                        if not strict:
                            write(item)
                    if deadline is not None and time.perf_counter() > deadline:
                        # Incomplete strict answers are refused even if a citation already appeared.
                        partial = re.sub(r"\s*\[[\d,\s]*$", "", "".join(parts))
                        return {
                            **_validated_answer(partial, chunk_ids, strict=strict, incomplete=True),
                            "generation_attempts": 1,
                            "usage_operation": operation,
                            "truncated": False,
                            "aborted": True,
                            "timings_ms": {"generate": _elapsed_ms(start)},
                        }
            if completion is None:
                raise RuntimeError(f"{chat.name} stream ended without a Completion")
            usage = ModelUsage(
                operation,
                completion.model,
                completion.input_tokens,
                completion.output_tokens,
            )
            if tracker := state.get("budget_tracker"):
                tracker.record(usage)
            validated = _validated_answer(
                completion.text, chunk_ids, strict=strict, incomplete=completion.truncated
            )
            if strict and validated["found"]:
                write(validated["answer"])
            return {
                **validated,
                "generation_attempts": 1,
                "usage_operation": operation,
                "truncated": completion.truncated,
                "model": completion.model,
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
                "usage": [usage],
                "timings_ms": {"generate": _elapsed_ms(start)},
            }

        first = attempt("generate")
        if policy != "retry" or not first.get("policy_refused") or first.get("aborted"):
            return first
        second = attempt("generate_retry", GROUNDING_RETRY_SUFFIX)
        if not second:  # cancelled before the retry produced a result
            return second
        # Keep per-call accounting separate: fallback pricing and actual retry cost must not merge.
        return {
            **second,
            "input_tokens": first.get("input_tokens", 0) + second.get("input_tokens", 0),
            "output_tokens": first.get("output_tokens", 0) + second.get("output_tokens", 0),
            "usage": [*first.get("usage", []), *second.get("usage", [])],
            "generation_attempts": 2,
            "timings_ms": {"generate": _elapsed_ms(start)},
        }

    graph = StateGraph(QueryState)
    graph.add_node("embed_query", closes_fresh_connection(embed_query))
    graph.add_node("retrieve", closes_fresh_connection(retrieve))
    graph.add_node("generate", closes_fresh_connection(generate))
    graph.add_node("refuse", closes_fresh_connection(refuse))
    graph.add_node("condense", closes_fresh_connection(condense))
    graph.add_conditional_edges(
        START,
        lambda s: "condense" if s.get("history") else "embed_query",
        ["condense", "embed_query"],
    )
    graph.add_edge("condense", "embed_query")
    graph.add_edge("embed_query", "retrieve")
    graph.add_conditional_edges("retrieve", gate, ["generate", "refuse"])
    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)
    return graph.compile()
