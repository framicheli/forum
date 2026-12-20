import io
import os

import pytest
from django.core.exceptions import ImproperlyConfigured
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.handlers.wsgi import WSGIRequest
from django.http import HttpResponse

from config.middleware import MaxBodySizeMiddleware
from config.security import INSECURE_SECRET_KEY, check_anonymous_access, check_secret_key


@pytest.mark.parametrize(
    ("debug", "key", "raises"),
    [
        (False, INSECURE_SECRET_KEY, True),
        (True, INSECURE_SECRET_KEY, False),
        (False, "x" * 50, False),
    ],
)
def test_check_secret_key(debug, key, raises):
    if raises:
        with pytest.raises(ImproperlyConfigured):
            check_secret_key(debug=debug, secret_key=key)
    else:
        check_secret_key(debug=debug, secret_key=key)


@pytest.mark.parametrize(
    ("debug", "require", "allow", "raises"),
    [
        (False, False, False, True),  # production with anonymous access: refuse to start
        (False, False, True, False),  # ...unless explicitly allowed
        (True, False, False, False),  # local development
        (False, True, False, False),
    ],
)
def test_anonymous_access_needs_debug_or_explicit_opt_in(debug, require, allow, raises):
    def check():
        check_anonymous_access(debug=debug, require_api_key=require, allow_anonymous=allow)

    if raises:
        with pytest.raises(ImproperlyConfigured, match="RAG_ALLOW_ANONYMOUS"):
            check()
    else:
        check()


@pytest.mark.parametrize("length", ["invalid", "-1"])
def test_invalid_content_length_is_rejected(client, length):
    response = client.get("/healthz", CONTENT_LENGTH=length)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_content_length"


def test_oversized_body_is_rejected_before_parsing(client, settings):
    settings.INGEST_MAX_FILE_BYTES = 0
    response = client.post("/api/query/", data=b"x" * 1_100_000, content_type="application/json")
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


@pytest.mark.django_db
def test_upload_endpoint_allows_files_up_to_the_ingest_limit(client, settings):
    """POST /api/documents/ takes INGEST_MAX_FILE_BYTES, not the 1 MiB non-upload cap."""
    settings.REQUEST_MAX_BODY_BYTES = 1024
    settings.INGEST_MAX_FILE_BYTES = 64 * 1024
    body = b"# Big\n\n" + b"word " * 4000  # ~20 KB: above the general cap, under the ingest one
    upload = SimpleUploadedFile("big.md", body)
    assert client.post("/api/documents/", {"file": upload}).status_code == 202
    assert (
        client.post("/api/query/", data=b"x" * 2048, content_type="application/json").status_code
        == 413
    )


def test_upload_endpoint_still_rejects_bodies_past_the_ingest_limit(client, settings):
    settings.INGEST_MAX_FILE_BYTES = 0
    huge = SimpleUploadedFile("huge.md", b"x" * 1_100_000)  # past 0 + 1 MiB multipart overhead
    response = client.post("/api/documents/", {"file": huge})
    assert response.status_code == 413


def test_chunked_body_is_limited_by_bytes_actually_read(settings):
    settings.REQUEST_MAX_BODY_BYTES = 16
    request = WSGIRequest(
        {
            "REQUEST_METHOD": "POST",
            "PATH_INFO": "/api/query/",
            "CONTENT_TYPE": "application/octet-stream",
            "SERVER_NAME": "testserver",
            "SERVER_PORT": "80",
            "wsgi.url_scheme": "http",
            "wsgi.input": io.BytesIO(b"x" * 17),
            "wsgi.input_terminated": True,
        }
    )

    def read_body(req):
        assert not req.META.get("CONTENT_LENGTH")
        _ = req.body
        return HttpResponse()

    response = MaxBodySizeMiddleware(read_body)(request)
    assert response.status_code == 413


def test_secure_settings_when_not_debug():
    import json
    import os
    import subprocess
    import sys

    code = (
        "import json, config.settings as s;"
        "print(json.dumps([s.SECURE_HSTS_SECONDS, s.SECURE_SSL_REDIRECT,"
        " s.SECURE_PROXY_SSL_HEADER, s.ALLOWED_HOSTS, s.SESSION_COOKIE_SECURE,"
        " s.CSRF_COOKIE_SECURE, s.SECURE_REDIRECT_EXEMPT]))"
    )
    env = {**os.environ, "DJANGO_DEBUG": "false", "DOMAIN": "example.com"}
    env.pop("DJANGO_SECURE_SSL_REDIRECT", None)
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    hsts, redirect, header, hosts, session_secure, csrf_secure, exempt = json.loads(out.stdout)
    assert hsts == 31536000
    assert redirect is True
    assert header == ["HTTP_X_FORWARDED_PROTO", "https"]
    assert "example.com" in hosts and "localhost" in hosts
    assert "web" in hosts
    assert session_secure is True
    assert csrf_secure is True
    assert exempt == [r"^healthz$", r"^readyz$", r"^metrics$"]


@pytest.mark.django_db
def test_ssl_redirect_exempts_health_and_metrics(client, settings):
    settings.SECURE_SSL_REDIRECT = True
    settings.SECURE_REDIRECT_EXEMPT = [r"^healthz$", r"^readyz$", r"^metrics$"]
    settings.ALLOWED_METRICS_CIDRS = ["127.0.0.1/32"]
    assert client.get("/readyz", REMOTE_ADDR="127.0.0.1").status_code != 301
    assert client.get("/metrics", REMOTE_ADDR="127.0.0.1").status_code != 301
    assert client.post("/api/query/", {}).status_code == 301


def test_generation_deadline_must_be_positive():
    from config.security import check_generation_deadline

    check_generation_deadline(1)
    for bad in (0, -5):
        with pytest.raises(ImproperlyConfigured, match="RAG_GENERATION_DEADLINE_SECONDS"):
            check_generation_deadline(bad)


def test_generation_deadline_default_depends_on_the_provider():
    import subprocess
    import sys

    from config.security import default_generation_deadline

    assert default_generation_deadline("ollama") == 600
    assert default_generation_deadline("openai") == default_generation_deadline("anthropic") == 120

    def deadline(**env):
        code = "from config import settings; print(settings.RAG_GENERATION_DEADLINE_SECONDS)"
        out = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "DJANGO_DEBUG": "true", **env},
            capture_output=True,
            text=True,
            check=True,
        )
        return int(out.stdout)

    assert deadline(LLM_PROVIDER="ollama") == 600
    assert deadline(LLM_PROVIDER="openai", OPENAI_API_KEY="x") == 120
    assert deadline(LLM_PROVIDER="ollama", RAG_GENERATION_DEADLINE_SECONDS="30") == 30
