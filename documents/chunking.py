"""Section-aware chunking.

Chunks never cross a top-level section boundary unless they're too small to stand alone,
paragraphs are packed up to a token target, and consecutive chunks of the same section
overlap by a few paragraphs so an answer spanning a split isn't lost.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache

from .parsing import Section

logger = logging.getLogger(__name__)

TokenCounter = Callable[[str], int]

# Bump when parsing or chunking output changes to invalidate ingestion fingerprints.
CHUNKER_VERSION = "9"


@dataclass(frozen=True, slots=True)
class ChunkSpec:
    target_tokens: int = 600
    max_tokens: int = 800
    overlap_tokens: int = 80
    min_tokens: int = 150


@dataclass(slots=True)
class ChunkDraft:
    heading_path: str
    anchor: str
    text: str
    token_count: int
    article: str = ""


@cache
def default_token_counter() -> TokenCounter:
    """cl100k token counts; falls back to a ~4 chars/token estimate if the encoding is absent.

    Exact counts only matter for sizing, so the fallback keeps ingestion working offline.
    """
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        return lambda text: len(encoding.encode(text, disallowed_special=()))
    except Exception:  # network failure while fetching the encoding file, etc.
        logger.warning("tiktoken encoding unavailable; estimating token counts")
        return lambda text: max(1, len(text) // 4)


def _paragraphs(text: str) -> list[str]:
    """Split on blank lines, but keep an indented code block glued to the line introducing it."""
    raw = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    merged: list[str] = []
    for para in raw:
        if merged and para.startswith((" ", "\t")) and merged[-1].rstrip().endswith(":"):
            merged[-1] = f"{merged[-1]}\n\n{para}"
        else:
            merged.append(para)
    return merged


def _hard_split(word: str, count: TokenCounter, limit: int) -> Iterator[str]:
    """Slice an over-limit word into pieces that fit; halves a piece until it does."""
    size = max(1, len(word) * limit // count(word))
    pos = 0
    while pos < len(word):
        n = min(size, len(word) - pos)
        while n > 1 and count(word[pos : pos + n]) > limit:  # count may not be linear
            n //= 2
        yield word[pos : pos + n]
        pos += n


def _split_oversized(text: str, count: TokenCounter, limit: int) -> Iterator[str]:
    """Split a single paragraph that exceeds the hard limit: by lines, then by words."""
    buffer: list[str] = []
    for line in text.splitlines():
        candidate = "\n".join([*buffer, line])
        if buffer and count(candidate) > limit:
            yield "\n".join(buffer)
            buffer = []
        if count(line) > limit:
            piece: list[str] = []
            for word in line.split(" "):
                if piece and count(" ".join([*piece, word])) > limit:
                    yield " ".join(piece)
                    piece = []
                if count(word) > limit:  # unbreakable run: slice by characters
                    yield from _hard_split(word, count, limit)
                    continue
                piece.append(word)
            buffer = [" ".join(piece)] if piece else []
        else:
            buffer.append(line)
    if buffer:
        yield "\n".join(buffer)


def chunk_sections(
    sections: list[Section], spec: ChunkSpec, count: TokenCounter | None = None
) -> list[ChunkDraft]:
    count = count or default_token_counter()
    chunks: list[ChunkDraft] = []

    # 1. Units: (section index, paragraph text, tokens), with oversized paragraphs split.
    units: list[tuple[int, str, int]] = []
    for index, section in enumerate(sections):
        for para in _paragraphs(section.text):
            tokens = count(para)
            if tokens > spec.max_tokens:
                for piece in _split_oversized(para, count, spec.max_tokens):
                    units.append((index, piece, count(piece)))
            else:
                units.append((index, para, tokens))

    # 2. Greedy packing.
    current: list[tuple[int, str, int]] = []

    def size(items: list[tuple[int, str, int]]) -> int:
        return sum(t for _, _, t in items)

    def emit() -> None:
        first_section = sections[current[0][0]]
        parts: list[str] = []
        last_index = current[0][0]
        for index, text, _ in current:
            if index != last_index and sections[index].headings:
                # A merged-in subsection: keep its heading inline so the text still reads well.
                parts.append(sections[index].headings[-1])
            parts.append(text)
            last_index = index
        body = "\n\n".join(parts)
        chunks.append(
            ChunkDraft(
                heading_path=first_section.heading_path,
                anchor=first_section.anchor,
                article=first_section.article,
                text=body,
                token_count=count(body),
            )
        )

    for unit in units:
        if current:
            same_section = unit[0] == current[-1][0]
            tokens = size(current)
            too_big = tokens + unit[2] > spec.target_tokens
            boundary = not same_section and tokens >= spec.min_tokens
            if too_big or boundary:
                overlap: list[tuple[int, str, int]] = []
                if same_section and spec.overlap_tokens:
                    for item in reversed(current):
                        if size(overlap) + item[2] > spec.overlap_tokens:
                            break
                        overlap.insert(0, item)
                    if size(overlap) + unit[2] > spec.max_tokens:
                        overlap.clear()
                # If the whole chunk overlaps, keep growing it instead of emitting it twice.
                if len(overlap) < len(current):
                    emit()
                    current = overlap
        current.append(unit)
    if current:
        emit()
    return chunks
