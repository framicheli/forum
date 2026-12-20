"""Turn raw documents into a title plus a list of sections, each with its heading path.

Keeping the heading path lets every chunk carry its context ("QuerySet API > select_related")
both in the embedded text and in the citation link (section anchor).
"""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass, field
from itertools import groupby

from bs4 import BeautifulSoup, Tag


class ParseError(ValueError):
    """The document can't be parsed; retrying won't help."""


@dataclass(slots=True)
class Section:
    headings: list[str]
    text: str
    anchor: str = ""
    article: str = ""  # normalized article number ("1453", "2quinquies") for legal references

    @property
    def heading_path(self) -> str:
        return " > ".join(self.headings)


@dataclass(slots=True)
class ParsedDocument:
    title: str
    sections: list[Section] = field(default_factory=list)


def make_anchor(text: str) -> str:
    """Same algorithm as docutils' make_id, which is what Sphinx uses for section ids."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = re.sub(r"^[^a-z]+", "", text)
    return text.strip("-")


def parse(
    content: bytes,
    fmt: str,
    *,
    fallback_title: str = "",
    max_pdf_pages: int | None = None,
    max_extracted_chars: int | None = None,
) -> ParsedDocument:
    if fmt == "pdf":
        doc = _parse_pdf(content, max_pages=max_pdf_pages, max_chars=max_extracted_chars)
    elif fmt == "constitution":
        from .constitution import parse_snapshot

        doc = parse_snapshot(content)
    elif fmt == "akn":
        from .akn import parse_akn  # akn imports this module's types

        doc = parse_akn(content)
    else:
        text = _decode(content)
        parser = {
            "rst": _parse_rst,
            "markdown": _parse_markdown,
            "html": _parse_html,
            "text": _parse_text,
        }.get(fmt)
        if parser is None:
            raise ParseError(f"Unsupported format {fmt!r}")
        doc = parser(text)
    doc.title = doc.title or fallback_title
    doc.sections = [s for s in doc.sections if s.text.strip()]
    if not doc.sections:
        raise ParseError("Document contains no extractable text")
    if (
        max_extracted_chars is not None
        and sum(len(s.text) for s in doc.sections) > max_extracted_chars
    ):
        raise ParseError("Document extracts to too much text")
    return doc


def _decode(content: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1")


# --- reStructuredText -------------------------------------------------------

_ADORNMENT = re.compile(r"""^([=\-~^"'`#*+.:_])\1{2,}\s*$""")
_DIRECTIVE = re.compile(r"^(\s*)\.\.\s+([\w:-]+)::\s*(.*)$")
_LABEL = re.compile(r"^\s*\.\.\s+_([^:]+):\s*$")
_COMMENT = re.compile(r"^\s*\.\.(\s.*)?$")
_OPTION = re.compile(r"^\s+:[\w-]+:(\s.*)?$")
_ROLE = re.compile(r":(?:[\w-]+:)*[\w-]+:`([^`]+)`")
_LINK = re.compile(r"`([^`<]+?)\s*(?:<[^>]+>)?`__?")
_LITERAL = re.compile(r"``(.+?)``", re.S)

_DROP_BLOCK = {"toctree", "raw", "image", "figure", "include", "index", "contents", "only"}
_DROP_LINE = {"currentmodule", "module", "highlight", "snippet", "default-role"}
_CODE = {"code-block", "sourcecode", "code", "console"}
_ADMONITIONS = {
    "note", "warning", "seealso", "admonition", "tip", "important",
    "attention", "caution", "danger", "hint",
}  # fmt: skip
_VERSIONS = {
    "versionadded": "New in version {}.",
    "versionchanged": "Changed in version {}.",
    "deprecated": "Deprecated since version {}.",
}


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _clean_inline(text: str) -> str:
    def role(match: re.Match[str]) -> str:
        inner = match.group(1)
        explicit = re.match(r"^(.*?)\s*<[^>]+>$", inner, re.S)
        if explicit:
            return explicit.group(1)
        inner = inner.lstrip("!")
        if inner.startswith("~"):
            inner = inner[1:].rsplit(".", 1)[-1]
        return f"`{inner}`"

    text = _ROLE.sub(role, text)
    text = _LITERAL.sub(r"`\1`", text)
    text = _LINK.sub(r"\1", text)
    text = text.replace("\\ ", "")
    text = re.sub(r"\\(.)", r"\1", text)
    return text


def _rst_body(lines: list[str]) -> str:
    """Strip Sphinx markup from body lines while keeping code blocks verbatim."""
    out: list[tuple[bool, str]] = []  # (is_code, line)
    literal_base: int | None = None  # indent of the paragraph that opened a literal block
    i = 0
    while i < len(lines):
        line = lines[i]

        if literal_base is not None:
            if line.strip() and _indent(line) <= literal_base:
                literal_base = None
            else:
                out.append((True, line))
                i += 1
                continue

        directive = _DIRECTIVE.match(line)
        if directive:
            pad = " " * _indent(line)
            base = len(pad)
            name = directive.group(2).split(":")[-1]
            arg = directive.group(3).strip()
            i += 1
            while i < len(lines) and _OPTION.match(lines[i]) and _indent(lines[i]) > base:
                i += 1
            if name in _DROP_BLOCK:
                while i < len(lines) and (not lines[i].strip() or _indent(lines[i]) > base):
                    i += 1
                continue
            if name in _VERSIONS:
                out.append((False, pad + _VERSIONS[name].format(arg)))
            elif name == "admonition":
                out.append((False, pad + arg + ":"))
            elif name in _ADMONITIONS:
                out.append(
                    (False, pad + ("See also" if name == "seealso" else name.capitalize()) + ":")
                )
                if arg:
                    out.append((False, pad + arg))
            elif name in _CODE:
                literal_base = base
            elif name not in _DROP_LINE and arg:
                # API directives (method, class, setting, ...): keep the signature, it's
                # exactly what people search for.
                out.append((False, pad + arg))
            continue

        if _LABEL.match(line) or _COMMENT.match(line):
            i += 1
            continue

        stripped = line.rstrip()
        if stripped.endswith("::"):
            literal_base = _indent(line)
            head = stripped[:-2].rstrip()
            if head:
                out.append((False, head + ":"))
        else:
            out.append((False, stripped))
        i += 1

    # Clean inline markup over whole prose runs: roles and links often wrap across lines.
    parts = []
    for is_code, group in groupby(out, key=lambda item: item[0]):
        joined = "\n".join(line for _, line in group)
        parts.append(joined if is_code else _clean_inline(joined))
    text = "\n".join(parts)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _parse_rst(text: str) -> ParsedDocument:
    lines = text.splitlines()
    styles: list[tuple[str, bool]] = []  # heading adornment styles in order of appearance
    stack: list[str] = []
    anchors: list[str] = []
    sections: list[Section] = []
    body: list[str] = []
    pending_label = ""
    title = ""

    def flush() -> None:
        if body:
            sections.append(
                Section(
                    headings=list(stack),
                    text=_rst_body(body),
                    anchor=anchors[-1] if anchors else "",
                )
            )
            body.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        label = _LABEL.match(line)
        if label:
            pending_label = make_anchor(label.group(1))  # Sphinx normalises label ids too

        overline = bool(_ADORNMENT.match(line)) and i + 2 < len(lines)
        if overline:
            heading, under = lines[i + 1], lines[i + 2]
            is_heading = (
                bool(heading.strip())
                and bool(_ADORNMENT.match(under))
                and under.strip()[0] == line.strip()[0]
                and len(under.strip()) >= len(heading.strip())
            )
            if is_heading:
                style = (line.strip()[0], True)
                consumed = 3
            else:
                overline = False
        if not overline:
            is_heading = (
                bool(line.strip())
                and _indent(line) == 0
                and bool(_ADORNMENT.match(nxt))
                and len(nxt.strip()) >= len(line.strip())
                and not _ADORNMENT.match(line)
            )
            if is_heading:
                heading = line
                style = (nxt.strip()[0], False)
                consumed = 2

        if is_heading:
            flush()
            if style not in styles:
                styles.append(style)
            level = styles.index(style)
            heading_text = _clean_inline(heading.strip()).replace("`", "")
            del stack[level:]
            del anchors[level:]
            stack.append(heading_text)
            anchors.append(pending_label or make_anchor(heading_text))
            pending_label = ""
            if level == 0 and not title:
                title = heading_text
            i += consumed
            continue

        if line.strip() and not label:
            pending_label = ""  # a label only names the heading directly after it
        body.append(line)
        i += 1
    flush()
    # The title anchor would just point at the page top; drop it for cleaner URLs.
    for section in sections:
        if len(section.headings) <= 1:
            section.anchor = ""
    return ParsedDocument(title=title, sections=sections)


# --- Markdown ---------------------------------------------------------------

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_FENCE = re.compile(r"^\s*(```|~~~)")


def _md_anchor(text: str) -> str:
    text = re.sub(r"[^\w\- ]", "", text.lower()).strip()
    return re.sub(r"\s", "-", text)


def _parse_markdown(text: str) -> ParsedDocument:
    stack: list[tuple[int, str]] = []
    sections: list[Section] = []
    body: list[str] = []
    in_fence = False
    title = ""

    def flush() -> None:
        if body:
            anchor = _md_anchor(stack[-1][1]) if len(stack) > 1 else ""
            sections.append(Section([h for _, h in stack], "\n".join(body).strip(), anchor))
            body.clear()

    for line in text.splitlines():
        if _MD_FENCE.match(line):
            in_fence = not in_fence
        heading = None if in_fence else _MD_HEADING.match(line)
        if heading:
            flush()
            level, heading_text = len(heading.group(1)), heading.group(2).replace("`", "")
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading_text))
            title = title or heading_text
            continue
        body.append(line)
    flush()
    return ParsedDocument(title=title, sections=sections)


# --- HTML -------------------------------------------------------------------

_HTML_HEADINGS = ("h1", "h2", "h3", "h4")
_HTML_BLOCKS = ("div", "p", "li", "pre", "td", "th", "dd", "dt", "blockquote", "figcaption")


def _parse_html(text: str) -> ParsedDocument:
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "noscript", "svg"]):
        tag.decompose()
    for tag in soup("header"):  # site headers go; an article's own header holds its title
        if not tag.find_parent(["main", "article"]):
            tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""

    stack: list[tuple[int, str, str]] = []
    sections: list[Section] = []
    body: list[str] = []

    def flush() -> None:
        if body:
            sections.append(
                Section([h for _, h, _ in stack], "\n\n".join(body), stack[-1][2] if stack else "")
            )
            body.clear()

    for element in root.find_all([*_HTML_HEADINGS, *_HTML_BLOCKS]):
        if not isinstance(element, Tag):
            continue
        if element.name in _HTML_HEADINGS:
            flush()
            level = int(element.name[1])
            heading_text = element.get_text(" ", strip=True)
            while stack and stack[-1][0] >= level:
                stack.pop()
            anchor = str(element.get("id") or "")
            stack.append((level, heading_text, anchor))
            title = title or heading_text
        # Index only leaf blocks to avoid duplicating nested text. Loose text in parents is lost.
        elif not element.find([*_HTML_BLOCKS, *_HTML_HEADINGS]):
            separator = "" if element.name == "pre" else " "
            block = element.get_text(separator, strip=element.name != "pre")
            if block.strip():
                body.append(block)
    flush()
    return ParsedDocument(title=title, sections=sections)


# --- PDF and plain text -----------------------------------------------------


def _parse_pdf(
    content: bytes, *, max_pages: int | None = None, max_chars: int | None = None
) -> ParsedDocument:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(content))
        if max_pages is not None and len(reader.pages) > max_pages:
            raise ParseError(f"PDF has more than {max_pages} pages")
        pages: list[str] = []
        extracted = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            extracted += len(text)
            if max_chars is not None and extracted > max_chars:
                raise ParseError("PDF extracts to too much text")
            pages.append(text)
        title = str(reader.metadata.title) if reader.metadata and reader.metadata.title else ""
    except ParseError:
        raise
    except Exception as exc:  # pypdf leaks AssertionError, KeyError, ... on bad files
        raise ParseError(f"Invalid PDF: {exc}") from exc
    sections = [Section([f"Page {n}"], text) for n, text in enumerate(pages, start=1)]
    return ParsedDocument(title=title, sections=sections)


def _parse_text(text: str) -> ParsedDocument:
    return ParsedDocument(title="", sections=[Section([], text.strip())])
