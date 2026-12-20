"""VACUUM ANALYZE documents_chunk, then rebuild its indexes without blocking queries."""

from __future__ import annotations

import logging
import time
from typing import Any

from django.core.management.base import BaseCommand, CommandError
from django.db import connection

logger = logging.getLogger(__name__)

# The article btree is included: it bloats like the others under delete/re-ingest churn.
INDEXES = ("chunk_embedding_hnsw", "chunk_search_gin", "chunk_article_idx")


class Command(BaseCommand):
    help = "VACUUM (ANALYZE) documents_chunk and REINDEX its indexes CONCURRENTLY."

    def handle(self, *args: Any, **options: Any) -> None:
        # VACUUM and REINDEX CONCURRENTLY refuse to run in a transaction: stay in autocommit.
        failed = []
        with connection.cursor() as cursor:
            for label, sql in [("vacuum", "VACUUM (ANALYZE) documents_chunk")] + [
                (name, f"REINDEX INDEX CONCURRENTLY {name}") for name in INDEXES
            ]:
                start = time.monotonic()
                try:
                    cursor.execute(sql)
                except Exception:
                    # A failed CONCURRENTLY rebuild can leave an invalid *_ccnew index to drop.
                    logger.exception("maintain_index: %s failed", label)
                    failed.append(label)
                    continue
                logger.info("maintain_index: %s took %.1fs", label, time.monotonic() - start)
        if failed:
            raise CommandError(f"failed: {', '.join(failed)}")
