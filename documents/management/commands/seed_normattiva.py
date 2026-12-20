"""Download Normattiva's "Codici" collection (current text, Akoma Ntoso) and queue each code.

Idempotent: codes whose text, embedding model and chunking settings are
unchanged are skipped without touching the queue. Documents are keyed by the act's URN, not by
file name: Normattiva renames the file whenever the in-force ("vigenza") date changes.

The ZIP is read in memory, never extracted, so member paths can't escape anywhere.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
import time
import zipfile
from argparse import ArgumentParser
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from django.conf import settings
from django.core.files.base import ContentFile
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from accounts.audit import record_audit
from accounts.models import AuditEvent
from documents import constitution, ingestion
from documents.akn import akn_urn, confirms_whole_act_repeal, explicit_article_repeals
from documents.models import Collection, Document
from documents.parsing import ParseError, Section, parse
from documents.services import resubmit, withdraw_document
from providers import get_embedding_provider

COLLECTION_URL = (
    "https://api.normattiva.it/t/normattiva.api/bff-opendata/v1/api/v1/collections/download/"
    "collection-preconfezionata?nome=Codici&formato=AKN&formatoRichiesta=V"
)
ACT_URL = "https://www.normattiva.it/uri-res/N2Ls?"
_VIGENZA = re.compile(r"VIGENZA_(\d{4})-?(\d{2})-?(\d{2})")  # real files: 2026-03-03
logger = logging.getLogger(__name__)
MAX_ARCHIVE_BYTES = 200 * 1024 * 1024  # the collection is ~11 MB
DOWNLOAD_ATTEMPTS = 4
RETRY_DELAY_SECONDS = 5

# Default corpus: well-known codes that also cover both XML layouts and a base64 file.
CODES: dict[str, tuple[str, str]] = {
    "cc": ("REGIO DECRETO_19420316_262", "Codice civile"),
    "cp": ("REGIO DECRETO_19301019_1398", "Codice penale"),
    "cpc": ("REGIO DECRETO_19401028_1443", "Codice di procedura civile"),
    "consumo": ("DECRETO LEGISLATIVO_20050906_206", "Codice del consumo"),
    "privacy": (
        "DECRETO LEGISLATIVO_20030630_196",
        "Codice in materia di protezione dei dati personali",
    ),
    "cad": ("DECRETO LEGISLATIVO_20050307_82", "Codice dell'amministrazione digitale"),
    "strada": ("DECRETO LEGISLATIVO_19920430_285", "Nuovo codice della strada"),
}


@dataclass(frozen=True)
class _Act:
    urn: str
    code: str
    title: str
    valid_as_of: date | None
    fmt: Document.Format
    filename: str
    content: bytes
    digest: str
    repeal: bool = False


def _expected_urn(folder: str) -> str:
    kind, stamp, number = folder.split("_")
    return f"urn:nir:stato:{kind.lower().replace(' ', '.')}:{date.fromisoformat(stamp)};{number}"


def _check_revision(existing: Document, stamp: date | None) -> None:
    for previous in (existing.valid_as_of, existing.published_valid_as_of):
        if previous and (stamp is None or stamp < previous):
            raise CommandError(f"Older or undated replacement for {existing.source_uri}")


def _check_inventory(
    existing: Document | None, slug: str, sections: list[Section], content: bytes
) -> None:
    # The approving decree alone is valid XML but does not contain the code itself.
    if slug in ("cc", "cp", "cpc"):
        title = CODES[slug][1].casefold()
        if not any(
            s.anchor.startswith(":") and s.headings[0].casefold() == title for s in sections
        ):
            raise CommandError(f"Incomplete {slug}: missing code attachments")
    if not existing or existing.published_generation is None:
        return

    # An article can span chunks, and separate annexes can repeat the same number.
    def identity(article: str, heading: str) -> tuple[str, str]:
        return article, heading.rpartition(" > Art. ")[0]

    published = existing.chunks.exclude(article="").values_list("article", "heading_path")
    missing = {identity(article, path) for article, path in published}
    missing.difference_update(identity(s.article, s.heading_path) for s in sections)
    if missing:
        missing.difference_update(
            identity(s.article, s.heading_path) for s in explicit_article_repeals(content)
        )
    if missing:
        raise CommandError(f"Incomplete {slug}: review missing articles {sorted(missing)[:10]}")


def _vigenza(member: str) -> date | None:
    """In-force date from a member name like ".../1942-04-04_042U0262_VIGENZA_2026-11-20_V0.xml"."""
    match = _VIGENZA.search(member)
    try:
        return date(*map(int, match.groups())) if match else None
    except ValueError:
        return None


def _reviewed_constitution() -> tuple[bytes, date]:
    stamp, _, digest = settings.NORMATTIVA_CONSTITUTION_REVIEW.partition(":")
    today = datetime.now(ZoneInfo("Europe/Rome")).date()
    try:
        verified = date.fromisoformat(stamp)
    except ValueError as exc:
        raise CommandError("Constitution requires a review date and SHA-256") from exc
    if verified > today or not re.fullmatch("[a-f0-9]{64}", digest):
        raise CommandError("Invalid Constitution review date or SHA-256")
    with httpx.Client() as client:
        content = constitution.snapshot(
            *constitution.fetch_constitution(client, today, reviewed_on=verified)
        )
    if hashlib.sha256(content).hexdigest() != digest:
        raise CommandError(
            "Constitution changed; review text and applicability notes before publishing"
        )
    return content, verified


class Command(BaseCommand):
    help = "Download Normattiva's Codici collection and queue the codes for ingestion."

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument("--zip", type=Path, help="Use an already downloaded collection ZIP.")
        parser.add_argument(
            "--codes",
            default="",
            help=f"Comma-separated subset of: {', '.join(CODES)}, cost (reviewed Constitution).",
        )
        parser.add_argument(
            "--all", action="store_true", help="Every code in the collection (~40)."
        )
        parser.add_argument("--refresh", action="store_true", help="Re-download the ZIP.")
        parser.add_argument(
            "--collection", default="codici", help="Target collection slug (default: codici)."
        )
        parser.add_argument(
            "--sync", action="store_true", help="Ingest inline instead of via Celery."
        )

    def handle(self, *args: Any, **options: Any) -> None:
        # Only an unscoped live refresh proves the whole managed corpus was checked.
        full_check = (
            options["refresh"]
            and options["collection"] == "codici"
            and not (options["zip"] or options["codes"] or options["all"])
        )
        if not full_check:
            self._seed(options)
            return
        try:
            expected = self._seed(options)
        except CommandError:
            record_audit(
                "corpus.refresh_failed",
                actor=AuditEvent.Actor.MANAGEMENT,
                target_type="collection",
                target_id="codici",
            )
            raise
        record_audit(
            "corpus.refresh",
            actor=AuditEvent.Actor.MANAGEMENT,
            target_type="collection",
            target_id="codici",
            metadata={"expected": expected},
        )

    def _seed(self, options: dict[str, Any]) -> dict[str, str]:
        expected: dict[str, str] = {}
        selected = {s.strip() for s in options["codes"].split(",") if s.strip()}
        unknown = sorted(selected - set(CODES) - {"cost"})
        if unknown:
            raise CommandError(
                f"Unknown codes: {', '.join(unknown)}. Known: {', '.join(CODES)}, cost"
            )
        archive_only = options["zip"] or options["all"]
        if "cost" in selected and archive_only:
            raise CommandError("cost is not in the Codici archive; omit --zip and --all")
        include_cost = "cost" in selected or (
            not selected and not archive_only and settings.NORMATTIVA_CONSTITUTION_REVIEW
        )
        slugs = (selected or set(CODES)) - {"cost"}
        curated = {folder: (slug, title) for slug, (folder, title) in CODES.items()}
        wanted = None if options["all"] else {CODES[slug][0] for slug in slugs}

        try:
            collection = Collection.objects.get(slug=options["collection"])
        except Collection.DoesNotExist:
            raise CommandError(f"Unknown collection: {options['collection']}") from None
        embedder = get_embedding_provider()
        spec = ingestion.chunk_spec(Document.Format.AKN)
        counts = {"queued": 0, "unchanged": 0, "skipped": 0, "withdrawn": 0}
        queued: list[tuple[int, int]] = []  # (id, generation)

        def submit(act: _Act) -> None:
            with transaction.atomic():
                document, created = Document.objects.select_for_update().get_or_create(
                    collection=collection,
                    source_uri=f"normattiva:{act.urn}",
                    defaults={"format": act.fmt, "generation": 0},
                )
                _check_revision(document, act.valid_as_of)
                if document.status == Document.Status.WITHDRAWN and not act.repeal:
                    raise CommandError(f"Reinstatement requires review: {act.urn}")
                if not created and (
                    (
                        document.status == Document.Status.READY
                        and document.ingested_fingerprint == act.digest
                    )
                    or (
                        document.status
                        in (
                            Document.Status.QUEUED,
                            Document.Status.PROCESSING,
                            Document.Status.WITHDRAWN,
                        )
                        and document.submitted_fingerprint == act.digest
                    )
                ):
                    counts["unchanged"] += 1
                    return
                document.format = act.fmt
                if act.code:
                    document.code = act.code
                if act.title:
                    document.title = act.title
                document.source_url = ACT_URL + act.urn
                document.valid_as_of = act.valid_as_of
                resubmit(
                    document,
                    new_file=(act.filename, ContentFile(act.content)),
                    enqueue=not options["sync"] and not act.repeal,
                    submitted_fingerprint=act.digest,
                )
                if act.repeal:
                    withdraw_document(document, "Explicit whole-act repeal in Normattiva")
                    counts["withdrawn"] += 1
                    return
            queued.append((document.pk, document.generation))
            counts["queued"] += 1

        def preflight(archive: Path) -> list[_Act]:
            members, counts["skipped"], dates = self._read_members(archive, wanted)
            required = wanted
            if required is None:
                # Local --all imports may contain only extras, never silently lose managed acts.
                known = Document.objects.filter(collection=collection, code__in=CODES).values_list(
                    "code", flat=True
                )
                required = {CODES[slug][0] for slug in known} if options["zip"] else set(curated)
            missing = required - members.keys()
            if missing:
                raise CommandError(f"Incomplete Normattiva export: {sorted(missing)}")
            prepared = []
            managed = {_expected_urn(folder): folder for folder in curated}
            today = datetime.now(ZoneInfo("Europe/Rome")).date()
            for folder, content in sorted(members.items()):
                try:
                    urn = akn_urn(content)
                except ParseError as exc:
                    raise CommandError(f"Invalid source {folder}: {exc}") from exc
                if (folder in curated or urn in managed) and managed.get(urn) != folder:
                    raise CommandError(f"Unexpected identity for {folder}: {urn}")
                if urn == constitution.URN:
                    counts["skipped"] += 1
                    continue
                stamp = dates[folder]
                if (folder in curated and not stamp) or (stamp and stamp > today):
                    raise CommandError(f"Invalid in-force date for {folder}: {stamp}")
                existing = (
                    Document.objects.select_for_update()
                    .filter(collection=collection, source_uri=f"normattiva:{urn}")
                    .first()
                )
                if existing:
                    _check_revision(existing, stamp)
                slug, title = curated.get(folder, (folder.replace(" ", "_"), ""))
                digest = ingestion.fingerprint(
                    content,
                    embedder,
                    spec,
                    title=title or (existing.title if existing else ""),
                    source_url=ACT_URL + urn,
                    valid_as_of=stamp,
                )
                if folder in curated:
                    expected[slug] = digest
                if (
                    existing
                    and existing.status == Document.Status.READY
                    and existing.ingested_fingerprint == digest
                ):
                    counts["unchanged"] += 1
                    continue
                repeal = False
                try:
                    parsed = parse(content, Document.Format.AKN)
                except ParseError as exc:
                    if not existing and folder not in curated:
                        self.stderr.write(f"skipped {folder}: {exc}")
                        counts["skipped"] += 1
                        continue
                    if not confirms_whole_act_repeal(content):
                        raise CommandError(f"Cannot verify {folder}: {exc}") from exc
                    if not existing:
                        counts["skipped"] += 1
                        continue
                    repeal = True
                else:
                    if folder in curated:
                        _check_inventory(existing, slug, parsed.sections, content)
                prepared.append(
                    _Act(
                        urn,
                        slug if folder in curated else "",
                        title,
                        stamp,
                        Document.Format.AKN,
                        f"{slug}.xml",
                        content,
                        digest,
                        repeal,
                    )
                )
            if sum(act.repeal for act in prepared) > 1:
                raise CommandError("Multiple withdrawals require manual review")
            return prepared

        if slugs:
            source = (
                nullcontext(options["zip"])
                if options["zip"]
                else self._download(refresh=options["refresh"], cache=slugs == set(CODES))
            )
            with source as archive, transaction.atomic():
                for act in preflight(archive):
                    submit(act)

        # A failed article fetch must not strand synchronous ZIP submissions.
        cost_error = None
        if include_cost:
            try:
                content, verified = _reviewed_constitution()
            except (CommandError, ParseError, httpx.HTTPError) as exc:
                cost_error = exc
                counts["skipped"] += 1
            else:
                title = constitution.TITLE
                digest = ingestion.fingerprint(
                    content,
                    embedder,
                    ingestion.chunk_spec(Document.Format.CONSTITUTION),
                    title=title,
                    source_url=ACT_URL + constitution.URN,
                    valid_as_of=verified,
                )
                expected["cost"] = digest
                submit(
                    _Act(
                        constitution.URN,
                        "cost",
                        title,
                        verified,
                        Document.Format.CONSTITUTION,
                        "cost.json",
                        content,
                        digest,
                    )
                )

        failed: list[int] = []
        if options["sync"]:
            for document_id, generation in queued:
                claimed: list[ingestion.Claim] = []
                try:
                    ingestion.ingest_document(
                        document_id, generation, embedder=embedder, on_claim=claimed.append
                    )
                except Exception as exc:
                    if claimed:
                        ingestion.mark_failed(
                            document_id, generation, str(exc), lease_owner=claimed[0].owner
                        )
                    self.stderr.write(f"failed {document_id}: {exc}")
                    failed.append(document_id)

        record_audit(
            "corpus.seed",
            actor=AuditEvent.Actor.MANAGEMENT,
            target_type="collection",
            target_id=collection.slug,
            metadata={"source": "normattiva", "refresh": bool(options.get("refresh")), **counts},
        )
        self.stdout.write(
            self.style.SUCCESS(
                f"Normattiva: {counts['queued']} queued, {counts['unchanged']} unchanged, "
                f"{counts['skipped']} skipped, {counts['withdrawn']} withdrawn"
            )
        )
        if cost_error is not None:
            raise CommandError(f"Constitution not published: {cost_error}") from cost_error
        if failed:  # a partial corpus must not pass for a seeded one (e.g. before an eval)
            raise CommandError(f"{len(failed)} document(s) failed to ingest: {failed}")
        return expected

    def _read_members(
        self, archive: Path, wanted: set[str] | None
    ) -> tuple[dict[str, bytes], int, dict[str, date | None]]:
        """Require unambiguous managed entries; size-check before reading."""
        latest: dict[str, zipfile.ZipInfo] = {}
        try:
            with zipfile.ZipFile(archive) as zf:
                for info in zf.infolist():
                    parts = PurePosixPath(info.filename).parts
                    if info.is_dir() or len(parts) != 2 or not parts[1].endswith(".xml"):
                        continue
                    folder = parts[0]
                    if wanted is not None and folder not in wanted:
                        continue
                    if folder in latest and folder in {entry[0] for entry in CODES.values()}:
                        raise CommandError(f"Duplicate XML for {folder}")
                    if folder not in latest or info.filename > latest[folder].filename:
                        latest[folder] = info
                skipped = 0
                members: dict[str, bytes] = {}
                vigenze: dict[str, date | None] = {}
                for folder, info in latest.items():
                    # zipfile stops reading at the declared size, so this bounds memory too.
                    if info.file_size > settings.INGEST_MAX_FILE_BYTES:
                        if folder in {entry[0] for entry in CODES.values()}:
                            raise CommandError(f"Oversized managed XML: {folder}")
                        self.stderr.write(f"skipped {folder}: {info.file_size} bytes is too large")
                        skipped += 1
                        continue
                    members[folder] = zf.read(info)
                    vigenze[folder] = _vigenza(info.filename)
        except (zipfile.BadZipFile, OSError) as exc:
            raise CommandError(f"Can't read {archive}: {exc}") from exc
        return members, skipped, vigenze

    @contextmanager
    def _download(self, *, refresh: bool, cache: bool) -> Iterator[Path]:
        target = settings.CORPUS_DIR / "normattiva-codici-vigente.zip"
        if target.exists() and not refresh:
            yield target
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        self.stdout.write("Downloading the Normattiva Codici collection…")
        # Write to a temp file and rename, so a failed download never becomes the cache.
        fd, partial = tempfile.mkstemp(dir=target.parent, suffix=".partial")
        os.close(fd)
        try:
            # Each request 302s to a fresh one-time file-download link, which intermittently
            # answers 400; a new request mints a new link, so retry the whole thing.
            for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
                try:
                    with (
                        open(partial, "wb") as out,
                        httpx.Client(timeout=120, follow_redirects=True) as client,
                        client.stream("GET", COLLECTION_URL) as response,
                    ):
                        response.raise_for_status()
                        size = 0
                        for block in response.iter_bytes():
                            size += len(block)
                            if size > MAX_ARCHIVE_BYTES:
                                raise CommandError("Collection download exceeds the size limit")
                            out.write(block)
                    break
                except httpx.HTTPError as exc:
                    if attempt == DOWNLOAD_ATTEMPTS:
                        raise CommandError(f"Download failed: {exc}") from exc
                    self.stderr.write(f"Download attempt {attempt} failed ({exc}), retrying…")
                    time.sleep(RETRY_DELAY_SECONDS * attempt)
            yield Path(partial)
            if cache:
                os.replace(partial, target)
                self.stdout.write(f"Saved {target}")
        finally:
            Path(partial).unlink(missing_ok=True)
