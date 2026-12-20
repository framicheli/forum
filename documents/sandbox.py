"""Resource-bounded document parsing in a disposable Python subprocess."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from dataclasses import asdict
from typing import Any

from django.conf import settings

from .parsing import ParsedDocument, ParseError, Section, parse


def _parse_payload(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        try:
            import resource

            memory = payload["memory_bytes"]
            cpu = payload["cpu_seconds"]
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
            resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        except (ImportError, OSError, NotImplementedError):  # non-POSIX development hosts
            pass
        except ValueError:  # macOS refuses RLIMIT_AS ("current limit exceeds maximum limit")
            if sys.platform != "darwin":
                raise  # Linux (production) must never parse without the memory cap
        document = parse(
            base64.b64decode(payload["content"], validate=True),
            payload["format"],
            fallback_title=payload["fallback_title"],
            max_pdf_pages=payload["max_pages"],
            max_extracted_chars=payload["max_chars"],
        )
        return {"status": "ok", "document": asdict(document)}
    except ParseError as exc:
        return {"status": "error", "message": str(exc)}
    except BaseException as exc:  # a parser crash must become a permanent document failure
        return {"status": "error", "message": f"Parser failed: {exc.__class__.__name__}"}


def parse_document(content: bytes, fmt: str, *, fallback_title: str = "") -> ParsedDocument:
    """Parse inline in tests, or in a killable/resource-limited subprocess in production."""
    max_pages = settings.INGEST_MAX_PDF_PAGES
    max_chars = settings.INGEST_MAX_EXTRACTED_CHARS
    if not settings.INGEST_PARSE_ISOLATION:
        return parse(
            content,
            fmt,
            fallback_title=fallback_title,
            max_pdf_pages=max_pages,
            max_extracted_chars=max_chars,
        )

    request = {
        "content": base64.b64encode(content).decode(),
        "format": fmt,
        "fallback_title": fallback_title,
        "max_pages": max_pages,
        "max_chars": max_chars,
        "memory_bytes": settings.INGEST_PARSE_MEMORY_MB * 1024 * 1024,
        "cpu_seconds": max(1, settings.INGEST_PARSE_TIMEOUT_SECONDS + 1),
    }
    # subprocess, unlike multiprocessing, is allowed inside Celery's daemonic prefork children.
    try:
        process = subprocess.run(
            [sys.executable, "-m", "documents.sandbox"],
            input=json.dumps(request).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=settings.INGEST_PARSE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ParseError("Document parsing exceeded its time/resource limit") from exc
    if process.returncode != 0 or not process.stdout:
        raise ParseError("Document parser exceeded its resource limit or crashed")
    try:
        result = json.loads(process.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ParseError("Document parser returned a malformed response") from exc
    if result.get("status") != "ok":
        raise ParseError(str(result.get("message") or "Document parsing failed"))
    document = result["document"]
    return ParsedDocument(document["title"], [Section(**row) for row in document["sections"]])


if __name__ == "__main__":
    result = _parse_payload(json.load(sys.stdin.buffer))
    sys.stdout.buffer.write(json.dumps(result).encode())
