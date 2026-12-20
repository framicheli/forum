"""Download URL sources without turning the worker into an SSRF proxy."""

from __future__ import annotations

import ipaddress
import socket

import httpx

from providers import TransientProviderError

from .parsing import ParseError

MAX_REDIRECTS = 3


class FetchError(ParseError):
    """The URL can't be fetched; permanent."""


def _parse(url: str) -> httpx.URL:
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise FetchError(f"Invalid URL: {url}") from exc
    if parsed.scheme not in ("http", "https") or not parsed.host:
        raise FetchError(f"Only http(s) URLs are allowed: {url}")
    return parsed


def _resolve_public(url: str) -> str:
    """Resolve once; refuse if any address is non-global; return the first one."""
    parsed = _parse(url)
    hostname = parsed.raw_host.decode("ascii")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise FetchError(f"Cannot resolve {hostname}") from exc
    if not infos:
        raise FetchError(f"Cannot resolve {hostname}")
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global:
            raise FetchError(f"Refusing to fetch non-public address {address} for {url}")
    return str(infos[0][4][0])


def fetch_url(
    url: str,
    *,
    max_bytes: int,
    timeout: float = 30.0,
    transport: httpx.BaseTransport | None = None,
) -> tuple[bytes, str]:
    """Return (body, content-type). Re-validates the target on every redirect hop.

    Each hop connects to the exact IP that passed the check (no second DNS lookup to
    rebind), while Host, TLS SNI and certificate verification use the real hostname.
    """
    for _ in range(MAX_REDIRECTS + 1):
        ip = _resolve_public(url)
        parsed = _parse(url)
        headers = {"User-Agent": "forum/0.1", "Host": parsed.netloc.decode("ascii")}
        extensions = {"sni_hostname": parsed.raw_host.decode("ascii")}
        # A fresh client per hop: the pool is keyed by IP, so a reused TLS connection
        # could otherwise carry a request for a different hostname on the same IP.
        with httpx.Client(timeout=timeout, follow_redirects=False, transport=transport) as client:
            try:
                with client.stream(
                    "GET", parsed.copy_with(host=ip), headers=headers, extensions=extensions
                ) as resp:
                    if resp.is_redirect:
                        # Resolve against the original URL: resp.next_request carries the IP.
                        url = str(parsed.join(resp.headers["location"]))
                        continue
                    if resp.status_code >= 500:
                        raise TransientProviderError(f"{url} returned {resp.status_code}")
                    if resp.status_code >= 400:
                        raise FetchError(f"{url} returned {resp.status_code}")
                    body = bytearray()
                    for block in resp.iter_bytes():
                        body.extend(block)
                        if len(body) > max_bytes:
                            raise FetchError(f"{url} is larger than {max_bytes} bytes")
                    return bytes(body), resp.headers.get("content-type", "")
            except httpx.TransportError as exc:
                raise TransientProviderError(f"fetching {url}: {exc!r}") from exc
    raise FetchError(f"Too many redirects for {url}")
