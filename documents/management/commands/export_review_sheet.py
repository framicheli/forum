"""Write a Markdown sheet for the legal review of the golden question set."""

from __future__ import annotations

import hashlib
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from django.core.management.base import BaseCommand

from documents.management.commands.evaluate import EVAL_DIR
from documents.models import Chunk
from eval.metrics import EvalItem, load_questions


def _section(item: EvalItem) -> list[str]:
    lines = [f"## {item.id}", "", f"**Question:** {item.question}", ""]
    if not item.answerable:
        return [*lines, "expected: refusal", "", "- [ ] the corpus really has no answer", ""]
    sources = [("Expected", e) for e in item.expected]
    sources.extend(("Supporting (citation only)", e) for e in item.supporting)
    for label, e in sources:
        lines.append(f"**{label}:** `{e.heading_contains}` in `{e.source_uri}`")
        chunks = Chunk.objects.filter(
            document__collection__slug=item.collection,
            document__published_generation__isnull=False,
            document__source_uri=e.source_uri,
            heading_path__contains=e.heading_contains,
        ).order_by("ordinal")
        if not chunks:
            lines += ["", "**NOT FOUND IN CORPUS**", ""]
        for c in chunks:
            lines += [
                "",
                f"[{c.heading_path}]({c.source_url})",
                "",
                *(f"> {line}" for line in c.text.splitlines()),
                "",
            ]
    if item.supporting:
        lines.append("- [ ] supporting sources justify citations")
    return [
        *lines,
        "- [ ] correct article(s)",
        "- [ ] question is answerable as phrased",
        "",
    ]


class Command(BaseCommand):
    help = "Export the golden question set with each expected article's text for legal review."

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.jsonl")
        parser.add_argument("--out", type=Path, default=EVAL_DIR / "review-sheet.md")

    def handle(self, *args: Any, **options: Any) -> None:
        path: Path = options["questions"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines = [
            "# Golden set review",
            "",
            f"Applies to `{path.name}` with sha256 `{digest}`. Tick each box, or note the",
            "correct article next to it.",
            "",
        ]
        for item in load_questions(path):
            lines += _section(item)
        options["out"].write_text("\n".join(lines))
        self.stdout.write(f"wrote {options['out']}")
