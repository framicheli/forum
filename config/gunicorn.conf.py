"""Gunicorn settings (`gunicorn -c config/gunicorn.conf.py config.wsgi`)."""

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

# PROMETHEUS_MULTIPROC_DIR is set in the web service's environment (docker-compose.yml)

bind = "0.0.0.0:8000"
worker_class = "gthread"
workers = 3
threads = 8
timeout = 180
accesslog = "-"


def on_starting(_server: Any) -> None:
    if prom_dir := os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        shutil.rmtree(prom_dir, ignore_errors=True)
        Path(prom_dir).mkdir(parents=True, exist_ok=True)


def child_exit(_server: Any, worker: Any) -> None:
    from prometheus_client import multiprocess

    mark_dead: Callable[[int], None] = multiprocess.mark_process_dead
    mark_dead(worker.pid)
