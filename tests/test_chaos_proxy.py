"""The load-test fault proxy: passthrough streaming, injected faults, and real SDK routing."""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import anthropic
import httpx
import pytest

_spec = importlib.util.spec_from_file_location(
    "chaos_proxy", Path(__file__).resolve().parent.parent / "ops" / "chaos_proxy.py"
)
assert _spec and _spec.loader
chaos = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chaos)

MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "stub-model",
    "content": [{"type": "text", "text": "hello from upstream"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 3, "output_tokens": 4},
}


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen: list[tuple[str, str, bytes, str]] = []

    def log_message(self, *args) -> None:
        pass

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Upstream.seen.append((self.path, self.headers.get("x-api-key", ""), body, self.command))
        if self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for i in range(3):
                self.wfile.write(f"data: {i}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.05)
            return
        data = json.dumps(MESSAGE).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _start(server: ThreadingHTTPServer) -> str:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture
def proxy() -> Iterator[str]:
    Upstream.seen = []
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    upstream_url = _start(upstream)
    server = chaos.serve(0, chaos.parse_upstreams(f"anthropic={upstream_url}"))
    url = _start(server)
    yield url
    server.shutdown()
    upstream.shutdown()


def _set(proxy: str, **fault: object) -> dict[str, object]:
    response = httpx.post(f"{proxy}/_chaos", json=fault)
    assert response.status_code == 200, response.text
    result: dict[str, object] = response.json()
    return result


def test_parse_upstreams_rejects_bad_specs():
    assert chaos.parse_upstreams("a=http://x:1, b=https://y/") == {
        "a": "http://x:1",
        "b": "https://y",
    }
    with pytest.raises(ValueError):
        chaos.parse_upstreams("a=ftp://x")


def test_passthrough_streams_chunks_and_forwards_path_and_headers(proxy):
    started = time.perf_counter()
    arrivals = []
    with httpx.stream(
        "POST", f"{proxy}/anthropic/stream/x?q=1", content=b"{}", headers={"x-api-key": "k"}
    ) as response:
        assert response.status_code == 200
        for _chunk in response.iter_raw():
            arrivals.append(time.perf_counter() - started)
    assert Upstream.seen[0][:2] == ("/stream/x?q=1", "k")
    # Streamed, not buffered: the first bytes arrive well before the last.
    assert arrivals[0] < arrivals[-1] - 0.05


def test_unknown_upstream_and_bad_mode(proxy):
    assert httpx.post(f"{proxy}/nope/v1").status_code == 404
    assert httpx.post(f"{proxy}/_chaos", json={"mode": "explode"}).status_code == 400


def test_error_fault_is_per_target_and_clears(proxy):
    _set(proxy, target="anthropic", mode="error", status=529)
    assert httpx.post(f"{proxy}/anthropic/v1/messages", content=b"{}").status_code == 529
    assert not Upstream.seen  # never reached the provider
    assert httpx.get(f"{proxy}/_chaos").json()["anthropic"]["mode"] == "error"
    assert _set(proxy, target="anthropic", mode="ok") == {}
    assert httpx.post(f"{proxy}/anthropic/v1/messages", content=b"{}").status_code == 200


def test_slow_fault_delays_the_response(proxy):
    _set(proxy, mode="slow", delay_s=0.3)
    started = time.perf_counter()
    assert httpx.post(f"{proxy}/anthropic/v1/messages", content=b"{}").status_code == 200
    assert time.perf_counter() - started >= 0.3


def test_stall_fault_sends_a_first_chunk_then_goes_silent(proxy):
    _set(proxy, mode="stall", delay_s=2)
    with (
        httpx.stream(
            "POST", f"{proxy}/anthropic/stream/x", content=b"{}", timeout=httpx.Timeout(0.5)
        ) as response,
        pytest.raises(httpx.ReadTimeout),
    ):
        for _chunk in response.iter_raw():
            pass


def test_reset_fault_drops_the_connection(proxy):
    _set(proxy, mode="reset")
    with pytest.raises(httpx.TransportError):
        httpx.post(f"{proxy}/anthropic/v1/messages", content=b"{}")


def test_anthropic_sdk_routes_through_the_proxy(proxy):
    client = anthropic.Anthropic(api_key="sk-test", base_url=f"{proxy}/anthropic", max_retries=0)
    message = client.messages.create(
        model="stub-model", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
    )
    block = message.content[0]
    assert isinstance(block, anthropic.types.TextBlock)
    assert block.text == "hello from upstream"
    assert Upstream.seen[0][0] == "/v1/messages"

    _set(proxy, target="anthropic", mode="error", status=503)
    with pytest.raises(anthropic.InternalServerError):
        client.messages.create(
            model="stub-model", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
        )
