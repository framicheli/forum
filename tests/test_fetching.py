import socket
from unittest import mock

import httpx
import pytest

from documents.fetching import FetchError, fetch_url


def _addr(ip: str) -> list[tuple[object, ...]]:
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sockaddr = (ip, 443, 0, 0) if family == socket.AF_INET6 else (ip, 443)
    return [(family, socket.SOCK_STREAM, 6, "", sockaddr)]


def _recording_transport(responses=None):
    requests: list[httpx.Request] = []
    queue = list(responses or [])

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return queue.pop(0) if queue else httpx.Response(200, content=b"ok")

    return httpx.MockTransport(handler), requests


def test_fetch_connects_to_the_validated_ip():
    transport, requests = _recording_transport()
    with mock.patch("documents.fetching.socket.getaddrinfo", return_value=_addr("93.184.216.34")):
        body, _ = fetch_url("https://example.com/doc", max_bytes=100, transport=transport)

    assert body == b"ok"
    (request,) = requests
    assert request.url.host == "93.184.216.34"
    assert request.url.path == "/doc"
    assert request.headers["host"] == "example.com"
    assert request.headers["user-agent"] == "forum/0.1"
    assert request.extensions["sni_hostname"] == "example.com"


def test_explicit_port_is_kept_on_the_ip_and_in_host():
    transport, requests = _recording_transport()
    with mock.patch(
        "documents.fetching.socket.getaddrinfo", return_value=_addr("93.184.216.34")
    ) as gai:
        fetch_url("https://example.com:8443/x", max_bytes=100, transport=transport)

    assert gai.call_args.args[:2] == ("example.com", 8443)
    (request,) = requests
    assert str(request.url) == "https://93.184.216.34:8443/x"
    assert request.headers["host"] == "example.com:8443"


def test_rebinding_after_validation_cannot_reach_a_private_ip():
    transport, requests = _recording_transport()
    with mock.patch(
        "documents.fetching.socket.getaddrinfo",
        side_effect=[_addr("93.184.216.34"), _addr("10.0.0.1")],
    ):
        fetch_url("http://example.com/", max_bytes=100, transport=transport)

    (request,) = requests
    assert request.url.host == "93.184.216.34"


def test_relative_redirect_keeps_the_original_hostname():
    transport, requests = _recording_transport([httpx.Response(302, headers={"location": "/next"})])
    with mock.patch("documents.fetching.socket.getaddrinfo", return_value=_addr("93.184.216.34")):
        fetch_url("https://example.com/start", max_bytes=100, transport=transport)

    first, second = requests
    assert first.url.path == "/start"
    assert second.url.host == "93.184.216.34"
    assert second.url.path == "/next"
    assert second.headers["host"] == "example.com"
    assert second.extensions["sni_hostname"] == "example.com"


def test_ipv6_target_is_bracketed():
    transport, requests = _recording_transport()
    with mock.patch(
        "documents.fetching.socket.getaddrinfo", return_value=_addr("2606:2800:220:1::1")
    ):
        fetch_url("https://example.com/", max_bytes=100, transport=transport)

    (request,) = requests
    assert "[2606:2800:220:1::1]" in str(request.url)
    assert request.headers["host"] == "example.com"


def test_private_address_is_refused():
    transport, requests = _recording_transport()
    with (
        mock.patch("documents.fetching.socket.getaddrinfo", return_value=_addr("10.0.0.1")),
        pytest.raises(FetchError),
    ):
        fetch_url("https://example.com/", max_bytes=100, transport=transport)

    assert requests == []


def test_redirect_to_a_private_host_is_refused_before_connecting():
    transport, requests = _recording_transport(
        [httpx.Response(302, headers={"location": "http://internal.local/admin"})]
    )
    ips = {"example.com": "93.184.216.34", "internal.local": "10.0.0.5"}
    with (
        mock.patch(
            "documents.fetching.socket.getaddrinfo",
            side_effect=lambda host, *a, **k: _addr(ips[host]),
        ),
        pytest.raises(FetchError),
    ):
        fetch_url("https://example.com/x", max_bytes=100, transport=transport)

    assert len(requests) == 1


def test_cross_host_redirect_uses_the_new_host_header_and_sni():
    transport, requests = _recording_transport(
        [httpx.Response(302, headers={"location": "https://other.org/y"})]
    )
    ips = {"example.com": "93.184.216.34", "other.org": "1.1.1.1"}
    with mock.patch(
        "documents.fetching.socket.getaddrinfo", side_effect=lambda host, *a, **k: _addr(ips[host])
    ):
        fetch_url("https://example.com/x", max_bytes=100, transport=transport)

    _, second = requests
    assert second.url.host == "1.1.1.1"
    assert second.headers["host"] == "other.org"
    assert second.extensions["sni_hostname"] == "other.org"
