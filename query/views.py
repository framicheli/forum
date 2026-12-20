from __future__ import annotations

import json
import logging
from collections.abc import Generator, Iterator
from dataclasses import asdict
from typing import Any, Literal, cast

from django.conf import settings
from django.db import OperationalError, close_old_connections
from django.db.models import Q
from django.http import StreamingHttpResponse
from rest_framework import serializers, status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.access import collection_forbidden, readable_collections
from accounts.models import ApiKey
from accounts.usage import BudgetUnavailable, QuotaExceeded
from accounts.usage import over_budget as ledger_over_budget
from config.logging import request_id_var
from config.metrics import QUERY_ERRORS
from providers import (
    CircuitOpen,
    Message,
    ProviderConfigError,
    ProviderError,
    ProviderOverloaded,
)
from providers.control import AdmissionLease, acquire_slot

from .graph import RequestDeadlineExceeded
from .models import QueryLog
from .service import QueryResult, answer_question, stream_answer

logger = logging.getLogger(__name__)


HISTORY_MAX_MESSAGES = 6
HISTORY_MAX_CHARS = 8000


class HistoryMessageSerializer(serializers.Serializer[dict[str, Any]]):
    role = serializers.ChoiceField(choices=["user", "assistant"])
    content = serializers.CharField()


def normalize_history(raw: list[dict[str, str]]) -> list[Message]:
    """User-first, strictly alternating turns, whatever the client sent.

    Providers reject anything else, which would surface as a 5xx for bad input: drop leading
    assistant turns, merge consecutive same-role turns.
    """
    turns: list[Message] = []
    for m in raw:
        if not turns and m["role"] == "assistant":
            continue
        if turns and turns[-1].role == m["role"]:
            turns[-1] = Message(turns[-1].role, f"{turns[-1].content}\n\n{m['content']}")
        else:
            turns.append(Message(cast(Literal["user", "assistant"], m["role"]), m["content"]))
    return turns


class QueryRequestSerializer(serializers.Serializer[dict[str, Any]]):
    question = serializers.CharField(min_length=3, max_length=2000, trim_whitespace=True)
    # Optional; omitted means every collection the key can read. Resolved in the view, where
    # unknown and unreadable slugs both get 403, so private slugs can't be probed.
    collections = serializers.ListField(
        child=serializers.SlugField(), required=False, allow_empty=False
    )
    top_k = serializers.IntegerField(
        min_value=1, max_value=settings.RAG_MAX_TOP_K, default=settings.RAG_DEFAULT_TOP_K
    )
    stream = serializers.BooleanField(default=False)
    history = HistoryMessageSerializer(  # type: ignore[call-arg]  # ListSerializer kwarg
        many=True, required=False, max_length=HISTORY_MAX_MESSAGES
    )

    def validate_history(self, value: list[dict[str, str]]) -> list[dict[str, str]]:
        if sum(len(m["content"]) for m in value) > HISTORY_MAX_CHARS:
            raise serializers.ValidationError(
                f"History is limited to {HISTORY_MAX_CHARS} characters in total."
            )
        return value


class AdmissionStreamingHttpResponse(StreamingHttpResponse):
    """Release query admission even when the streaming body is never iterated."""

    def __init__(self, *args: Any, admission: list[AdmissionLease], **kwargs: Any) -> None:
        self._admission = admission
        super().__init__(*args, **kwargs)

    def close(self) -> None:
        _release_admission(self._admission)
        super().close()


class QueryView(APIView):
    throttle_scope = "query"

    def post(self, request: Request) -> Response | StreamingHttpResponse:
        incoming = QueryRequestSerializer(data=request.data)
        incoming.is_valid(raise_exception=True)
        data = incoming.validated_data
        readable = {c.slug: c for c in readable_collections(request.auth)}
        requested = data.get("collections")
        if requested is None:
            collections = list(readable.values())
        elif forbidden := [s for s in requested if s not in readable]:
            return collection_forbidden(forbidden)
        else:
            collections = [readable[s] for s in dict.fromkeys(requested)]
        if over_budget(request):
            return _quota_exceeded()
        key_hash = _key_hash(request)
        leases: list[AdmissionLease] = []
        try:
            for scope, identity, limit in (
                ("global", "", settings.QUERY_MAX_CONCURRENT_GLOBAL),
                (
                    "key",
                    key_hash or request.META.get("REMOTE_ADDR", ""),
                    settings.QUERY_MAX_CONCURRENT_PER_KEY,
                ),
            ):
                if lease := acquire_slot(
                    f"query:{scope}",
                    identity,
                    limit,
                    settings.RAG_REQUEST_DEADLINE_SECONDS + 60,
                ):
                    leases.append(lease)
        except ProviderOverloaded:
            _release_admission(leases)
            overload_response = _error(
                "query_overloaded",
                "Too many concurrent queries. Retry shortly.",
                status.HTTP_503_SERVICE_UNAVAILABLE
                if scope == "global"
                else status.HTTP_429_TOO_MANY_REQUESTS,
            )
            overload_response["Retry-After"] = "1"
            return overload_response
        args = (data["question"], data["top_k"])
        kwargs: dict[str, Any] = {
            "key_id": _key_id(request),
            "key_hash": key_hash,
            "daily_token_budget": (
                request.auth.daily_token_budget if isinstance(request.auth, ApiKey) else None
            ),
            "collections": collections,
            "history": normalize_history(data.get("history", [])),
        }
        if data["stream"]:
            # Bypasses DRF rendering: the body is written after this view (and the request-id
            # middleware) returned, so the generator carries the request id itself.
            response = AdmissionStreamingHttpResponse(
                _sse(stream_answer(*args, **kwargs), request_id_var.get()),
                content_type="text/event-stream",
                admission=leases,
            )
            response["Cache-Control"] = "no-cache"
            response["X-Accel-Buffering"] = "no"
            return response
        try:
            result = answer_question(*args, **kwargs)
        except RequestDeadlineExceeded:
            return _error("request_deadline_exceeded", "The query exceeded its time limit.")
        except QuotaExceeded:
            return _quota_exceeded()
        except BudgetUnavailable:
            logger.exception("token budget store failed")
            return _error("budget_unavailable", "The token budget service is unavailable.")
        except ProviderError as exc:
            return _error(*_provider_failure(exc))
        finally:
            _release_admission(leases)
        return Response(_body(result))


def _body(result: QueryResult) -> dict[str, Any]:
    return {
        "answer": result.answer,
        "found": result.found,
        "grounded": result.grounded,
        "grounding_policy": result.grounding_policy,
        "policy_refused": result.policy_refused,
        "citations": [asdict(c) for c in result.citations],
        "disclaimer": result.disclaimer,
        "usage": {
            "latency_ms": result.latency_ms,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "model": result.model,
            "calls": [asdict(c) for c in result.calls],
            "truncated": result.truncated,
            "aborted": result.aborted,
            "reranked": result.reranked,
            "generation_attempts": result.generation_attempts,
            "steps_ms": result.timings_ms,
        },
        "request_id": result.request_id,
    }


def _release_admission(leases: list[AdmissionLease]) -> None:
    for lease in reversed(leases):
        lease.release()


def _provider_failure(exc: ProviderError) -> tuple[str, str]:
    if isinstance(exc, ProviderOverloaded):
        return "provider_overloaded", "The model provider is at capacity. Retry shortly."
    if isinstance(exc, CircuitOpen):
        return "provider_circuit_open", "The model provider is temporarily unavailable."
    if isinstance(exc, ProviderConfigError):
        logger.error("model provider misconfigured: %s", exc)
        return "provider_misconfigured", str(exc)
    logger.warning("model provider failed: %s", exc)
    return (
        "model_provider_unavailable",
        "The language model provider failed or timed out. Try again shortly.",
    )


def _event(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def _sse(events: Generator[str | QueryResult], request_id: str) -> Iterator[str]:
    """Server-Sent Events for stream_answer: delta*, then done or error.

    Closing this generator (the client left) closes `events`, which logs the query as aborted.
    """
    token = request_id_var.set(request_id)
    try:
        for item in events:
            if isinstance(item, QueryResult):
                yield _event("done", _body(item))
            else:
                yield _event("delta", {"text": item})
    except Exception as exc:
        if isinstance(exc, RequestDeadlineExceeded):
            code, message = "request_deadline_exceeded", "The query exceeded its time limit."
        elif isinstance(exc, QuotaExceeded):
            code, message = "quota_exceeded", "The daily token budget for this API key is used up."
        elif isinstance(exc, BudgetUnavailable):
            code, message = "budget_unavailable", "The token budget service is unavailable."
        elif isinstance(exc, ProviderError):
            code, message = _provider_failure(exc)
        elif isinstance(exc, OperationalError):  # pool exhausted or database unreachable
            logger.warning("streamed query: database unavailable: %s", exc)
            code, message = "database_unavailable", "The database is overloaded or unreachable."
        else:
            logger.exception("streamed query failed")
            code, message = "internal_error", "The answer could not be completed."
        QUERY_ERRORS.labels(code).inc()
        logger.warning("query %s failed code=%s", request_id, code)
        yield _event("error", {"code": code, "message": message, "request_id": request_id})
    finally:
        events.close()
        close_old_connections()
        request_id_var.reset(token)


class FeedbackSerializer(serializers.Serializer[dict[str, Any]]):
    rating = serializers.ChoiceField(choices=[1, -1])
    comment = serializers.CharField(max_length=2000, allow_blank=True, default="")


def _key_id(request: Request) -> str:
    return getattr(request.user, "pk", "") or ""


def _key_hash(request: Request) -> str:
    return request.auth.key_hash if isinstance(request.auth, ApiKey) else ""


class FeedbackView(APIView):
    throttle_scope = "query"

    def post(self, request: Request, request_id: str) -> Response:
        logs = QueryLog.objects.filter(request_id=request_id)
        if key_hash := _key_hash(request):
            # New rows use the full hash; the second branch keeps legacy prefix-only rows usable.
            logs = logs.filter(Q(key_hash=key_hash) | Q(key_hash="", key_id=_key_id(request)))
        else:
            logs = logs.filter(key_hash="", key_id="")
        log = logs.only("pk").first()
        if log is None:
            return Response(status=status.HTTP_404_NOT_FOUND)
        incoming = FeedbackSerializer(data=request.data)
        incoming.is_valid(raise_exception=True)
        # Conditional update: the first rating wins even under concurrent requests.
        updated = QueryLog.objects.filter(pk=log.pk, feedback__isnull=True).update(
            feedback=incoming.validated_data["rating"],
            feedback_comment=(
                incoming.validated_data["comment"] if settings.QUERY_LOG_STORE_CONTENT else ""
            ),
        )
        if not updated:
            return Response(status=status.HTTP_409_CONFLICT)
        return Response(status=status.HTTP_204_NO_CONTENT)


def over_budget(request: Request) -> bool:
    """Early check of today's used + reserved tokens; reservations are the authoritative gate."""
    key = request.auth
    return isinstance(key, ApiKey) and ledger_over_budget(key)


def _quota_exceeded() -> Response:
    return _error(
        "quota_exceeded",
        "The daily token budget for this API key is used up. It resets at 00:00 UTC.",
        status.HTTP_429_TOO_MANY_REQUESTS,
    )


def _error(
    code: str, message: str, http_status: int = status.HTTP_503_SERVICE_UNAVAILABLE
) -> Response:
    request_id = request_id_var.get()
    QUERY_ERRORS.labels(code).inc()
    logger.warning("query %s failed code=%s", request_id, code)
    return Response(
        {"error": {"code": code, "message": message}, "request_id": request_id},
        status=http_status,
    )
