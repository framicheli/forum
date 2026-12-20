import io
import logging
import re
import uuid
from collections.abc import Callable
from typing import Any

from django.conf import settings
from django.core.exceptions import RequestDataTooBig
from django.db import OperationalError
from django.http import HttpRequest, HttpResponse, JsonResponse

from config.logging import request_id_var

logger = logging.getLogger(__name__)

_MULTIPART_OVERHEAD = 1_048_576
_UPLOAD_PATH = re.compile(r"^/api/documents/?$")
_VALID_ID = re.compile(r"[\w-]{1,64}")


def _body_limit(request: HttpRequest) -> int:
    if _UPLOAD_PATH.fullmatch(request.path):
        return int(settings.INGEST_MAX_FILE_BYTES) + _MULTIPART_OVERHEAD
    return int(settings.REQUEST_MAX_BODY_BYTES)


def _too_large() -> JsonResponse:
    return JsonResponse(
        {"error": {"code": "payload_too_large", "message": "Request body too large."}},
        status=413,
    )


class SizeLimitedStream(io.RawIOBase):
    """Count bytes actually read"""

    def __init__(self, stream: Any, limit: int):
        self.stream = stream
        self.remaining = limit

    def readable(self) -> bool:
        return True

    def _size(self, size: int | None) -> int:
        return self.remaining + 1 if size is None or size < 0 else min(size, self.remaining + 1)

    def _check(self, data: bytes) -> bytes:
        self.remaining -= len(data)
        if self.remaining < 0:
            raise RequestDataTooBig("Request body exceeded the per-endpoint size limit")
        return data

    def read(self, size: int = -1) -> bytes:
        return self._check(self.stream.read(self._size(size)))

    def readline(self, size: int | None = -1) -> bytes:
        return self._check(self.stream.readline(self._size(size)))

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


class MaxBodySizeMiddleware:
    """Reject oversized declared bodies"""

    def __init__(self, get_response: Callable[[HttpRequest], HttpResponse]) -> None:
        self.get_response = get_response

    def __call__(self, request: HttpRequest) -> HttpResponse:
        try:
            declared = int(request.META.get("CONTENT_LENGTH") or 0)
            if declared < 0:
                raise ValueError
        except ValueError:
            return JsonResponse(
                {"error": {"code": "bad_content_length", "message": "Invalid Content-Length."}},
                status=400,
            )
        limit = _body_limit(request)
        if declared > limit:
            return _too_large()
        stream = (
            request.META["wsgi.input"]
            if request.META.get("wsgi.input_terminated")
            else request._stream
        )
        request._stream = SizeLimitedStream(stream, limit)  # type: ignore[assignment]
        try:
            return self.get_response(request)
        except RequestDataTooBig:
            return _too_large()


class RequestIdMiddleware:
    """Adopt a valid inbound X-Request-ID for logs and the response header"""

    def __init__(self, get_response: Callable[[HttpRequest], HttpResponse]) -> None:
        self.get_response = get_response

    def __call__(self, request: HttpRequest) -> HttpResponse:
        incoming = request.headers.get("X-Request-ID", "")
        rid = incoming if _VALID_ID.fullmatch(incoming) else f"req_{uuid.uuid4().hex[:16]}"
        token = request_id_var.set(rid)
        try:
            response = self.get_response(request)
        finally:
            request_id_var.reset(token)
        response["X-Request-ID"] = rid
        return response


def database_unavailable() -> JsonResponse:
    response = JsonResponse(
        {
            "error": {
                "code": "database_unavailable",
                "message": "The database is overloaded or unreachable. Retry shortly.",
            },
            "request_id": request_id_var.get(),
        },
        status=503,
    )
    response["Retry-After"] = "5"
    return response


class DatabaseUnavailableMiddleware:
    """A saturated connection pool (PoolTimeout) or an unreachable database"""

    def __init__(self, get_response: Callable[[HttpRequest], HttpResponse]) -> None:
        self.get_response = get_response

    def __call__(self, request: HttpRequest) -> HttpResponse:
        return self.get_response(request)

    def process_exception(self, _request: HttpRequest, exception: Exception) -> HttpResponse | None:
        if isinstance(exception, OperationalError):
            logger.warning("database unavailable: %s", exception)
            return database_unavailable()
        return None
