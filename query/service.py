from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from collections.abc import Generator
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from typing import Any

from django.conf import settings
from django.db import IntegrityError, transaction

from accounts.usage import TokenBudgetTracker
from config.logging import request_id_var
from config.metrics import observe_query
from documents.chunking import default_token_counter
from documents.ingestion import with_header
from documents.models import Collection
from providers import (
    Message,
    ProviderError,
    TransientProviderError,
    get_chat_provider,
    get_embedding_provider,
    get_rerank_provider,
)

from .fusion import fuse
from .graph import (
    DOC_WRAPPER_TOKENS,
    GroundingPolicy,
    PipelineConfig,
    QueryState,
    Ranker,
    build_query_graph,
    history_tokens,
)
from .models import QueryLog
from .prompts import GROUNDING_RETRY_SUFFIX, SYSTEM_PROMPT
from .references import parse_refs
from .retrieval import RetrievedChunk, article_lookup, text_search, vector_search
from .usage import ModelUsage

logger = logging.getLogger(__name__)

SNIPPET_CHARS = 280


@dataclass(frozen=True, slots=True)
class Citation:
    chunk_id: int
    title: str
    section: str
    url: str
    snippet: str
    score: float
    valid_as_of: str | None = None  # ISO in-force date of the cited text


@dataclass(slots=True)
class QueryResult:
    request_id: str
    answer: str
    found: bool
    grounded: bool
    truncated: bool
    citations: list[Citation]
    latency_ms: float
    input_tokens: int
    output_tokens: int
    model: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    calls: list[ModelUsage] = field(default_factory=list)
    disclaimer: str | None = None  # of the collection holding the first cited chunk
    aborted: bool = False  # generation stopped early (deadline): the answer is partial
    reranked: bool = False  # the cross-encoder ordered the chunks (false: off or degraded)
    grounding_policy: str = "warn"
    policy_refused: bool = False  # a REFUSE/RETRY policy replaced the model's answer
    generation_attempts: int = 0


def get_ranker() -> Ranker:
    """The production ranking path: fuse, rerank, truncate. The eval harness calls it too."""
    embedder = get_embedding_provider()
    model = f"{embedder.name}:{embedder.model}"

    def rank(
        question: str,
        embedding: list[float],
        top_k: int,
        *,
        collection_ids: list[int],
        degrade: bool = True,
    ) -> tuple[list[RetrievedChunk], bool]:
        """(top_k chunks, whether the reranker ordered them).

        degrade=False re-raises a reranker failure instead of keeping the fused order (eval).
        """
        n = max(settings.RAG_CANDIDATES, top_k)  # a small RAG_CANDIDATES must not cap top_k
        rankings = [
            vector_search(embedding, n, embedding_model=model, collection_ids=collection_ids)
        ]
        weights = [1.0]
        text_weight = settings.RAG_TEXT_WEIGHT
        reranker = get_rerank_provider()
        extra_n = settings.RAG_TEXT_RERANK_CANDIDATES if reranker is not None else 0
        by_language: dict[str, list[int]] = {}
        if text_weight > 0 or extra_n > 0:  # neither: skip the SQL, the output is the vector leg
            for pk, language in Collection.objects.filter(pk__in=collection_ids).values_list(
                "pk", "language"
            ):
                by_language.setdefault(language, []).append(pk)
        text_hits: list[RetrievedChunk] = []
        for language, ids in by_language.items():
            hits = text_search(
                question, n, collection_ids=ids, language=language, embedding_model=model
            )
            # ts_rank_cd is no cosine: zero it so fusion keeps only vector scores for the gate.
            hits = [replace(c, score=0.0) for c in hits]
            text_hits += hits[:extra_n]
            if text_weight > 0:
                rankings.append(hits)
                weights.append(text_weight)
        fused = fuse(rankings, limit=n, weights=weights)
        pinned: list[RetrievedChunk] = []
        if refs := parse_refs(question):
            # Explicit article references go first (their real cosine kept), then the fused rest.
            pinned = article_lookup(
                refs,
                collection_ids=collection_ids,
                embedding=embedding,
                embedding_model=model,
                unbound_limit=max(1, top_k // 2),  # keep slots for the fused results
            )
        seen = {c.chunk_id for c in pinned}
        rest = [c for c in fused if c.chunk_id not in seen]
        seen |= {c.chunk_id for c in rest}
        # Lexical-only hits join the rerank pool only: without a rerank score they have no
        # cosine for the gate, so the degraded (fused) order below never includes them.
        extras = list({c.chunk_id: c for c in text_hits if c.chunk_id not in seen}.values())
        extras = extras[:extra_n]  # several languages each add hits: keep the batch bounded
        reranked = False
        if reranker is not None and (pinned or rest or extras):
            pool = pinned + rest + extras
            try:
                scores = reranker.rerank(
                    question, [with_header(c.title, c.heading_path, c.text) for c in pool]
                )
                if len(scores) != len(pool):
                    raise TransientProviderError(f"{len(scores)} rerank scores for {len(pool)}")
            except ProviderError as exc:
                if not degrade:
                    raise
                logger.warning("rerank failed, keeping the fused order: %r", exc)
            else:
                scored = [replace(c, rerank_score=s) for c, s in zip(pool, scores, strict=True)]
                # The user named the pinned articles: they stay first, scored for the gate.
                pinned = scored[: len(pinned)]
                rest = sorted(scored[len(pinned) :], key=lambda c: -(c.rerank_score or 0.0))
                reranked = True
        return (pinned + rest)[:top_k], reranked

    return rank


@cache
def get_query_graph() -> Any:
    return build_query_graph(
        chat=get_chat_provider(),
        embedder=get_embedding_provider(),
        ranker=get_ranker(),
        config=PipelineConfig(
            min_score=settings.RAG_MIN_SCORE,
            min_rerank_score=settings.RAG_MIN_RERANK_SCORE,
            max_output_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
            max_context_tokens=settings.RAG_MAX_CONTEXT_TOKENS,
            temperature=settings.LLM_TEMPERATURE,
            generation_deadline=settings.RAG_GENERATION_DEADLINE_SECONDS,
            context_window_tokens=settings.RAG_MODEL_CONTEXT_TOKENS,
        ),
    )


def _snippet(text: str) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat if len(flat) <= SNIPPET_CHARS else flat[: SNIPPET_CHARS - 1].rsplit(" ", 1)[0] + "…"


def _citations(chunks: list[RetrievedChunk], cited_ids: list[int]) -> list[Citation]:
    by_id = {c.chunk_id: c for c in chunks}
    return [
        Citation(
            chunk_id=c.chunk_id,
            title=c.title,
            section=c.heading_path,
            url=c.url,
            snippet=_snippet(c.text),
            score=round(c.score, 4),
            valid_as_of=c.valid_as_of.isoformat() if c.valid_as_of else None,
        )
        for c in (by_id[i] for i in cited_ids)
    ]


def grounding_policy(collections: list[Collection]) -> GroundingPolicy:
    """Strictest policy wins, so adding a legal collection cannot weaken another one's policy."""
    policies = {c.grounding_policy for c in collections}
    if Collection.GroundingPolicy.RETRY in policies:
        return "retry"
    if Collection.GroundingPolicy.REFUSE in policies:
        return "refuse"
    return "warn"


def _disclaimer(
    chunks: list[RetrievedChunk],
    cited_ids: list[int],
    collections: list[Collection],
    policy_refused: bool,
) -> str | None:
    """The cited collection's disclaimer, or the selected strict collection's on a refusal."""
    if cited_ids:
        document_id = next(c.document_id for c in chunks if c.chunk_id == cited_ids[0])
        text = (
            Collection.objects.filter(document__pk=document_id)
            .values_list("disclaimer", flat=True)
            .first()
        )
        return text or None
    if policy_refused and grounding_policy(collections) != "warn":
        return next((c.disclaimer for c in collections if c.disclaimer), None)
    return None


def _initial_state(
    question: str,
    top_k: int,
    collections: list[Collection],
    history: list[Message],
    budget_tracker: TokenBudgetTracker,
) -> QueryState:
    return {
        "question": question,
        "history": history,
        "search_query": question,  # condense replaces it when there is history
        "top_k": top_k,
        "collection_ids": [c.pk for c in collections],
        "input_tokens": 0,
        "output_tokens": 0,
        "usage": [],
        "served": {},
        "budget_tracker": budget_tracker,
        "request_deadline": time.monotonic() + settings.RAG_REQUEST_DEADLINE_SECONDS,
        "grounding_policy": grounding_policy(collections),
        "timings_ms": {},
    }


def answer_question(
    question: str,
    top_k: int,
    *,
    graph: Any | None = None,
    key_id: str = "",
    collections: list[Collection],
    history: list[Message] | None = None,
    key_hash: str = "",
    daily_token_budget: int | None = None,
) -> QueryResult:
    """Searches only `collections` (required, so a forgotten argument can't widen access)."""
    start = time.perf_counter()
    tracker = TokenBudgetTracker(key_hash, daily_token_budget)
    try:
        state = (graph or get_query_graph()).invoke(
            _initial_state(question, top_k, collections, history or [], tracker)
        )
    except Exception:
        tracker.finish()
        raise
    aborted = state.get("aborted", False)  # generation deadline
    if aborted:
        state = _aborted_state(state, question, state.get("answer", ""))
    return _finish(
        state,
        start,
        question=question,
        key_id=key_id,
        collections=collections,
        aborted=aborted,
        budget_tracker=tracker,
    )


def stream_answer(
    question: str,
    top_k: int,
    *,
    graph: Any | None = None,
    key_id: str = "",
    collections: list[Collection],
    history: list[Message] | None = None,
    key_hash: str = "",
    daily_token_budget: int | None = None,
) -> Generator[str | QueryResult]:
    """answer_question, streamed: the model's text deltas, then the QueryResult.

    Warn mode streams raw model text with prompt-local citations. Strict policies emit only
    the validated answer with final citation IDs, or no deltas on refusal. If the client leaves
    or the stream fails, the query is still logged as aborted, with the partial answer and an
    estimate of the tokens the model was billed for.
    """
    start = time.perf_counter()
    cancel = threading.Event()
    tracker = TokenBudgetTracker(key_hash, daily_token_budget)
    state: QueryState = {
        **_initial_state(question, top_k, collections, history or [], tracker),
        "cancel": cancel,
    }
    parts: list[str] = []
    events = (graph or get_query_graph()).stream(state, stream_mode=["custom", "values"])
    completed = False
    try:
        for mode, payload in events:
            if mode == "custom":
                parts.append(payload)
                yield payload
            else:
                state = payload
        completed = True
    finally:
        cancel.set()  # the generate node stops reading the model at its next delta
        events.close()  # returns once the running node has
        aborted = not completed or state.get("aborted", False)
        if aborted:
            state = _aborted_state(state, question, "".join(parts))
        result = _finish(
            state,
            start,
            question=question,
            key_id=key_id,
            collections=collections,
            aborted=aborted,
            budget_tracker=tracker,
        )
    yield result


def _aborted_state(state: QueryState, question: str, partial: str) -> QueryState:
    """The final state of a stream that never got the model's Completion.

    An interrupted generation may bill its input even before producing text, so usage is
    estimated conservatively: streamed text for output and every retrieved chunk for input.
    """
    state = {**state, "answer": state.get("answer") or partial}
    no_completion = "grounded" not in state or state.get("aborted")
    attempted_generate = bool(partial or state.get("aborted") or state.get("chunks"))
    if attempted_generate and no_completion:
        count = default_token_counter()
        state["model"] = state.get("served", {}).get("model") or get_chat_provider().model
        operation = state.get("usage_operation", "generate")
        system = SYSTEM_PROMPT + (GROUNDING_RETRY_SUFFIX if operation == "generate_retry" else "")
        generate_input = (
            count(system)
            + count(question)
            + history_tokens(state)
            + sum(c.token_count + DOC_WRAPPER_TOKENS for c in state.get("chunks", []))
        )
        usage = ModelUsage(
            operation, state["model"], generate_input, count(partial), estimated=True
        )
        state["input_tokens"] = state.get("input_tokens", 0) + usage.input_tokens
        state["output_tokens"] = state.get("output_tokens", 0) + usage.output_tokens
        state["usage"] = [*state.get("usage", []), usage]
        state["budget_tracker"].record(usage)
    return state


def _finish(
    state: QueryState,
    start: float,
    *,
    question: str,
    key_id: str,
    collections: list[Collection],
    aborted: bool,
    budget_tracker: TokenBudgetTracker,
) -> QueryResult:
    """Build the result from the graph's final state, then observe and log it."""
    request_id = request_id_var.get()
    result = QueryResult(
        request_id=request_id,
        answer=state.get("answer", ""),
        found=state.get("found", False),
        grounded=state.get("grounded", False),
        truncated=state.get("truncated", False),
        aborted=aborted,
        reranked=state.get("reranked", False),
        grounding_policy=state.get("grounding_policy", "warn"),
        policy_refused=state.get("policy_refused", False),
        generation_attempts=state.get("generation_attempts", 0),
        citations=_citations(state.get("chunks", []), state.get("cited_ids", [])),
        disclaimer=_disclaimer(
            state.get("chunks", []),
            state.get("cited_ids", []),
            collections,
            state.get("policy_refused", False),
        ),
        latency_ms=round((time.perf_counter() - start) * 1000, 1),
        input_tokens=state.get("input_tokens", 0),
        output_tokens=state.get("output_tokens", 0),
        model=state.get("model", ""),
        timings_ms=state.get("timings_ms", {}),
        calls=state.get("usage", []),
    )
    top_score = state.get("top_score")
    observe_query(result, top_score)
    if settings.QUERY_LOG_ENABLED:
        fields = dict(
            key_id=key_id,
            key_hash=budget_tracker.key_hash,
            collection_slugs=[c.slug for c in collections],
            question=question if settings.QUERY_LOG_STORE_CONTENT else "",
            search_query=(
                state.get("search_query", question) if settings.QUERY_LOG_STORE_CONTENT else ""
            ),
            answer=result.answer if settings.QUERY_LOG_STORE_CONTENT else "",
            found=result.found,
            grounded=result.grounded,
            grounding_policy=result.grounding_policy,
            policy_refused=result.policy_refused,
            generation_attempts=result.generation_attempts,
            truncated=result.truncated,
            aborted=aborted,
            cited_chunk_ids=[c.chunk_id for c in result.citations],
            top_score=top_score,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            model=result.model,
            latency_ms=result.latency_ms,
            timings_ms=result.timings_ms,
            model_usage=[asdict(c) for c in result.calls],
        )
        try:
            try:
                with transaction.atomic():  # savepoint: a conflict must not poison an outer txn
                    QueryLog.objects.create(request_id=request_id, **fields)
            except IntegrityError:
                # Reused client X-Request-ID: keep it for correlation, store under a fresh id.
                request_id = f"req_{uuid.uuid4().hex[:16]}"
                with transaction.atomic():
                    QueryLog.objects.create(request_id=request_id, **fields)
                result.request_id = request_id
        except Exception:
            logger.exception("query log write failed request_id=%s", request_id)
    budget_tracker.finish()
    logger.info(
        "query %s found=%s grounded=%s truncated=%s aborted=%s latency_ms=%s tokens=%s/%s",
        result.request_id,
        result.found,
        result.grounded,
        result.truncated,
        aborted,
        result.latency_ms,
        result.input_tokens,
        result.output_tokens,
    )
    return result
