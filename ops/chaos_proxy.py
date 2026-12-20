"""Fault-injecting reverse proxy between the app and its model providers (load tests only).

Point the SDKs at it instead of the real API, for example
``ANTHROPIC_BASE_URL=http://chaos-proxy:8080/anthropic`` and
``OPENAI_BASE_URL=http://chaos-proxy:8080/openai/v1``. Each first path segment names an upstream
from ``CHAOS_UPSTREAMS`` (``name=url,...``); the rest of the path is forwarded unchanged and the
response body is streamed through as it arrives, so SSE generation keeps its timing.

Faults are set at run time, per upstream (or ``*`` for all), with ``POST /_chaos``::

    {"target": "anthropic", "mode": "error", "status": 503, "rate": 1.0}
    {"target": "*", "mode": "slow", "delay_s": 20}     # delay before the response starts
    {"target": "openai", "mode": "stall", "delay_s": 300}  # first chunk, then silence
    {"target": "anthropic", "mode": "reset"}             # close the connection, no response
    {"target": "*", "mode": "ok"}                        # clear

``GET /_chaos`` shows the current faults. The control endpoint has no authentication: run this
only on a private test network (compose profile ``chaos``), never in production.
"""

from __future__ import annotations

import json
import os
import random
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx

MODES = {"ok", "error", "slow", "stall", "reset"}
# Hop-by-hop headers (RFC 9110 7.6.1) plus the ones this proxy recomputes.
_DROP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


def parse_upstreams(spec: str) -> dict[str, str]:
    upstreams = {}
    for item in filter(None, (part.strip() for part in spec.split(","))):
        name, _, url = item.partition("=")
        if not name or not url.startswith(("http://", "https://")):
            raise ValueError(f"bad upstream {item!r}: expected name=http(s)://host")
        upstreams[name] = url.rstrip("/")
    return upstreams


class Faults:
    """Thread-safe fault table: a target-specific fault overrides the ``*`` one."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._faults: dict[str, dict[str, Any]] = {}

    def set(self, spec: dict[str, Any]) -> dict[str, Any]:
        mode = spec.get("mode", "ok")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}")
        target = str(spec.get("target", "*"))
        fault = {
            "mode": mode,
            "status": int(spec.get("status", 503)),
            "delay_s": float(spec.get("delay_s", 0)),
            "rate": min(1.0, max(0.0, float(spec.get("rate", 1.0)))),
        }
        with self._lock:
            if mode == "ok":
                if target == "*":
                    self._faults.clear()
                else:
                    self._faults.pop(target, None)
            else:
                self._faults[target] = fault
            return dict(self._faults)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._faults)

    def pick(self, target: str) -> dict[str, Any] | None:
        with self._lock:
            fault = self._faults.get(target) or self._faults.get("*")
        if fault and random.random() < fault["rate"]:  # noqa: S311 - fault sampling, not crypto
            return fault
        return None


def make_handler(upstreams: dict[str, str], faults: Faults, client: httpx.Client) -> type:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # one line per request on stderr
            sys.stderr.write(f"chaos-proxy {self.command} {self.path} {fmt % args}\n")

        def _json(self, status: int, body: Any) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _control(self) -> None:
            if self.command == "GET":
                self._json(200, faults.snapshot())
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                self._json(200, faults.set(json.loads(self.rfile.read(length) or b"{}")))
            except (ValueError, TypeError) as exc:
                self._json(400, {"error": str(exc)})

        def _proxy(self) -> None:
            if self.path.split("?")[0] in ("/_chaos", "/_chaos/"):
                self._control()
                return
            name, _, rest = self.path.lstrip("/").partition("/")
            if name not in upstreams:
                self._json(404, {"error": f"unknown upstream {name!r}"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""

            fault = faults.pick(name)
            if fault and fault["mode"] == "reset":
                # Abortive close (RST): the client sees a connection error, not a response.
                self.connection.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00"
                )
                self.close_connection = True
                return
            if fault and fault["mode"] == "error":
                self._json(fault["status"], {"error": {"type": "chaos", "message": "injected"}})
                return
            if fault and fault["mode"] == "slow":
                time.sleep(fault["delay_s"])

            headers = {k: v for k, v in self.headers.items() if k.lower() not in _DROP}
            request = client.build_request(
                self.command, f"{upstreams[name]}/{rest}", headers=headers, content=body
            )
            try:
                upstream = client.send(request, stream=True)
            except httpx.HTTPError as exc:
                self._json(502, {"error": f"upstream failed: {exc!r}"})
                return
            try:
                self.send_response(upstream.status_code)
                for key, value in upstream.headers.items():
                    if key.lower() not in _DROP:
                        self.send_header(key, value)
                # Close-delimited body: no re-chunking, bytes reach the client as they arrive.
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                first = True
                for chunk in upstream.iter_raw():
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    if first and fault and fault["mode"] == "stall":
                        time.sleep(fault["delay_s"])  # headers and one chunk, then silence
                    first = False
            except (BrokenPipeError, ConnectionResetError):
                pass  # the app gave up (deadline/cancel): stop reading upstream
            finally:
                upstream.close()

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _proxy

    return Handler


def serve(port: int, upstreams: dict[str, str]) -> ThreadingHTTPServer:
    faults = Faults()
    # No proxy-side timeout beyond the SDK's own: a slow upstream must look slow to the app.
    client = httpx.Client(timeout=httpx.Timeout(None, connect=10.0), follow_redirects=False)
    # All interfaces inside its container; compose publishes it on 127.0.0.1 only.
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(upstreams, faults, client))  # noqa: S104
    server.daemon_threads = True
    return server


if __name__ == "__main__":
    spec = os.environ.get(
        "CHAOS_UPSTREAMS",
        "anthropic=https://api.anthropic.com,openai=https://api.openai.com,"
        "ollama=http://ollama:11434",
    )
    server = serve(int(os.environ.get("CHAOS_PORT", "8080")), parse_upstreams(spec))
    sys.stderr.write(f"chaos-proxy listening on :{server.server_address[1]}\n")
    server.serve_forever()
