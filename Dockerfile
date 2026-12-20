FROM python:3.13-slim

RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    PATH="/opt/venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev
RUN pip uninstall -y pip && rm -rf /usr/local/lib/python3.13/ensurepip/_bundled

RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY manage.py ./
COPY accounts/ accounts/
COPY config/ config/
COPY documents/ documents/
COPY providers/ providers/
COPY query/ query/
COPY eval/ eval/
COPY ops/chaos_proxy.py ops/
RUN DJANGO_SECRET_KEY=collectstatic python manage.py collectstatic --noinput \
    && useradd --create-home --uid 1000 app \
    && mkdir -p /app/var/media /app/var/corpus /tmp/prom \
    && chown -R app:app /app/var /tmp/prom

USER app
EXPOSE 8000
CMD ["gunicorn", "-c", "config/gunicorn.conf.py", "config.wsgi"]
