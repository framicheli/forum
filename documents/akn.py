"""Akoma Ntoso (Normattiva open data) -> one Section per article.

Normattiva emits two layouts:

* article layout (newer codes): ``body//article`` with ``num``, optional ``heading`` and one
  ``paragraph`` per comma;
* attachment layout (the royal-decree codes: c.c., c.p., c.p.c.): the body is the approving
  decree, and every code article is an ``attachment/doc[@name="CODICE CIVILE-art. 1453"]``
  whose text is flat, with "Art. N.", the rubrica and the commi separated by blank lines.

Anchors are Normattiva URN suffixes, appended to the act URL by ingestion:
``~art2quinquies`` (article layout) or ``:2~art1453`` (attachment layout, ``:2`` = annex).

Hierarchy: article-layout codes keep the ``num`` of each enclosing book/title/chapter ("Libro IV",
"Titolo II") as a heading_path prefix. Never their heading text: Normattiva's is garbled
("TITOLO II ... <br> ((TITOLO ABROGATO ...")). The attachment layout is flat and has no hierarchy.
"""

from __future__ import annotations

import base64
import binascii
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator

from .parsing import ParsedDocument, ParseError, Section

_NS = "{http://docs.oasis-open.org/legaldocml/ns/akn/3.0}"
# Attachment names: "CODICE CIVILE-art. 1453", "Codice penale militare di pace - art. 1".
_ATTACHMENT_NAME = re.compile(r"^(.*?)\s*-\s*art\.\s*(\S.*)$")
# Leading "Art. 1453." / "Art. 155-sexies." / "Art. 734 bis." / "Art. 314/2." (attachment
# layout). Without a period it must end the line ("Art. 298") or precede the rubrica
# ("Art. 28 (Foro stabilito per accordo delle parti).").
_ART_PREFIX = re.compile(r"^Art\.\s*[\w/-]+(?:\s+[a-z]+)?\s*(?:\.\s*|$|(?=\())")
# "(Rubrica). Testo..." -> rubrica + rest; allows one level of nested parentheses.
_RUBRICA = re.compile(r"^\((?P<r>[^()]*(?:\([^()]*\)[^()]*)*)\)\.?\s*(?P<rest>.*)$", re.DOTALL)
_ABROGATED = re.compile(r"\b(?:articolo|provvedimento) abrogat", re.IGNORECASE)
# "1. COMMA ABROGATO DAL D.LGS. ..." on its own; longer paragraphs may carry real text too.
_ABROGATED_COMMA = re.compile(r"^(?:[\w-]+\.\s*)?comma abrogat", re.IGNORECASE)
# "----------- AGGIORNAMENTO (48) ..." to the end. At a paragraph start any dash rule opens a
# note; inside a comma's <p> only one followed by note wording does (tables use dash rules too).
_EDITORIAL_NOTE = re.compile(r"^-{5,}|\s-{5,}\s+(?=AGGIO[RN]|Nota\b|[^-]{0,200}?\bha disposto)")
_REDACTIONAL_CODE = re.compile(r"\s*\(\w+\)\s*$")
# Footnote references: "mesi.(111) (112a) ((273))", "capo (67) (72)". Stripped: a run right
# after punctuation (also "assenza.)) (272)", an amendment ending in it), or a run of 2+
# markers anywhere. A lone marker after a word ("R (87) 15") stays. Markers are balanced, so
# "((1) per le cause" (an amended list item) is no marker. After a colon, a lone ((N)) closed by
# punctuation is an amended value ("colonnelli: ((752)).", D.Lgs. 66/2010 tables) and stays.
_MARKER = r"(?:\(\(\d+[a-z]?\)\)|\(\d+[a-z]?\))"
_AMENDED_VALUE = r"\(\(\d+[a-z]?\)\)\s*[.;,]"
_FOOTNOTES = re.compile(
    rf"(?:(?<=[.;,])|(?<=[.;:,]\)\)))\s*{_MARKER}(?:\s*{_MARKER})*"
    rf"|(?<=:)\s*(?!{_AMENDED_VALUE}){_MARKER}(?:\s*{_MARKER})*"
    rf"|\s*{_MARKER}(?:\s*{_MARKER})+"
)


def _load(content: bytes) -> ET.Element:
    # A few Normattiva files are base64-encoded XML (e.g. the Codice del consumo).
    if not content.lstrip().startswith((b"<", b"\xef\xbb\xbf")):
        try:
            content = base64.b64decode(content.strip(), validate=True)
        except binascii.Error as exc:
            raise ParseError("Neither XML nor base64-encoded XML") from exc
    # Normattiva AKN does not need a DTD. Reject it up front so internal/external entities and
    # exponential expansion never reach expat (the byte limit alone cannot bound amplification).
    if re.search(rb"<!\s*(?:DOCTYPE|ENTITY)\b", content, re.IGNORECASE):
        raise ParseError("DTD/entity declarations are not allowed in Akoma Ntoso XML")
    try:
        return ET.fromstring(content)  # noqa: S314 - DTD/entities rejected above
    except ET.ParseError as exc:
        raise ParseError(f"Invalid Akoma Ntoso XML: {exc}") from exc


def akn_urn(content: bytes) -> str:
    """The act's URN (``urn:nir:stato:...``), its stable identity across in-force versions."""
    alias = _load(content).find(f".//{_NS}FRBRalias[@name='urn:nir']")
    urn = alias.get("value", "") if alias is not None else ""
    if not urn:
        raise ParseError("No urn:nir alias in document")
    return urn


def _paragraphs(text: str) -> list[str]:
    """Drop footnote markers and (( )) amendment markers; blank lines separate paragraphs,
    other whitespace folds."""
    text = _FOOTNOTES.sub("", text)
    # This also strips literal double parentheses, e.g. in "lettera a))".
    text = text.replace("((", "").replace("))", "")
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]


def _text(element: ET.Element | None) -> str:
    return " ".join(_paragraphs("".join(element.itertext()))) if element is not None else ""


def _rubrica(text: str) -> str:
    """'(Risolubilita' del contratto).' -> 'Risolubilita' del contratto'."""
    text = text.strip().rstrip(".").strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    return text


def confirms_whole_act_repeal(content: bytes) -> bool:
    """Only a standalone whole-act marker is affirmative evidence, not an empty parse."""
    root = _load(content)
    body = root.find(f".//{_NS}body")
    if body is None or root.find(f".//{_NS}attachment") is not None:
        return False
    articles = body.findall(f".//{_NS}article")
    if len(articles) != 1:
        return False
    paragraphs = articles[0].findall(f"{_NS}paragraph")
    return len(paragraphs) == 1 and bool(
        re.fullmatch(r"PROVVEDIMENTO ABROGATO(?:\s+DA\w*\s+.+)?\.?", _text(paragraphs[0]), re.I)
    )


def _split_rubrica(text: str) -> tuple[str, str]:
    """'(Rubrica). Testo...' -> ('Rubrica', 'Testo...'); ('', text) if it has no rubrica."""
    match = _RUBRICA.match(text.strip())
    return (match["r"].strip(), match["rest"].strip()) if match else ("", text)


def _heading(number: str, rubrica: str) -> str:
    return f"Art. {number} ({rubrica})" if rubrica else f"Art. {number}"


def _anchor_number(number: str) -> str:
    return re.sub(r"[^0-9a-z]", "", number.lower())  # "2-quinquies" -> "2quinquies"


def _keep(text: str) -> bool:
    # Repeal stubs have varying prefixes. Short articles quoting the phrase can also match.
    return bool(text) and not (len(text) < 300 and _ABROGATED.search(text))


def _commi(paras: list[str]) -> str:
    """Join commi, dropping abrogated ones and everything from Normattiva's editorial notes."""
    kept = []
    for para in paras:
        note = _EDITORIAL_NOTE.search(para)
        head = para[: note.start()].strip() if note else para
        if head and not (_ABROGATED_COMMA.match(head) and len(head) < 200):
            kept.append(head)
        if note:
            break
    return "\n\n".join(kept)


_HIERARCHY = {f"{_NS}{tag}" for tag in ("book", "title", "chapter")}


def _articles(element: ET.Element, prefix: list[str]) -> Iterator[tuple[ET.Element, list[str]]]:
    """Articles in document order with the nums of their enclosing book/title/chapter."""
    for child in element:
        if child.tag == f"{_NS}article":
            yield child, prefix
            continue
        num = _text(child.find(f"{_NS}num")) if child.tag in _HIERARCHY else ""
        # Normattiva sometimes emits a bare "-" as num: needs a letter or digit to be a label.
        yield from _articles(child, [*prefix, num] if re.search(r"\w", num) else prefix)


def _article_sections(articles: list[tuple[ET.Element, list[str]]]) -> list[Section]:
    sections = []
    for article, hierarchy in articles:
        number = article.get("eId", "").removeprefix("art_") or _text(
            article.find(f"{_NS}num")
        ).removeprefix("Art.").strip(" .")
        heading = _text(article.find(f"{_NS}heading"))
        paragraphs = article.findall(f"{_NS}paragraph")
        if paragraphs:
            rubrica, text = _rubrica(heading), _commi([_text(p) for p in paragraphs])
        else:  # Normattiva sometimes puts a whole inserted article inside <heading>
            rubrica, text = _split_rubrica(heading)
        article_id = _anchor_number(number)
        sections.append(
            Section([*hierarchy, _heading(number, rubrica)], text, f"~art{article_id}", article_id)
        )
    return sections


def _attachment_sections(
    docs: list[tuple[str, str, ET.Element]], *, deep_links: bool
) -> list[Section]:
    groups = list(dict.fromkeys(group for group, _, _ in docs))
    sections = []
    for group, number, doc in docs:
        body = doc.find(f".//{_NS}mainBody")
        paras = _paragraphs("".join(body.itertext())) if body is not None else []
        if paras:
            paras[0] = _ART_PREFIX.sub("", paras[0])
            if not paras[0]:
                paras.pop(0)
        rubrica = ""
        if paras:  # "(Rubrica)." alone, or followed by the first comma on the same line
            rubrica, paras[0] = _split_rubrica(paras[0])
            if not paras[0]:
                paras.pop(0)
        text = _commi(paras)
        # Annex numbers follow group order for c.c., c.p. and c.p.c., not necessarily body codes.
        article_id = _anchor_number(number)
        anchor = f":{groups.index(group) + 1}~art{article_id}" if deep_links else ""
        sections.append(Section([group, _heading(number, rubrica)], text, anchor, article_id))
    return sections


def _read_akn(content: bytes) -> ParsedDocument:
    root = _load(content)
    title_span = root.find(".//{*}span[@property='eli:title']")
    title = (
        _REDACTIONAL_CODE.sub("", title_span.get("content", "")) if title_span is not None else ""
    )

    body = root.find(f".//{_NS}body")
    articles = list(_articles(body, [])) if body is not None else []
    docs = []
    for attachment in root.iter(f"{_NS}attachment"):
        doc = attachment.find(f"{_NS}doc")
        name = _ATTACHMENT_NAME.match(doc.get("name", "")) if doc is not None else None
        if doc is not None and name:
            docs.append((name.group(1), name.group(2).strip(), doc))

    # Royal-decree codes (c.c., c.p., ...) live in the attachments, and the body is the short
    # approving decree; other codes have their text in the body and articled annexes.
    code_in_attachments = len(docs) > len(articles)
    sections = _article_sections(articles) + _attachment_sections(
        docs, deep_links=code_in_attachments
    )
    return ParsedDocument(title=title.strip(), sections=sections)


def parse_akn(content: bytes) -> ParsedDocument:
    doc = _read_akn(content)
    doc.sections = [s for s in doc.sections if _keep(s.text)]
    return doc


def explicit_article_repeals(content: bytes) -> Iterator[Section]:
    """An omitted or unparseable article is not evidence of repeal."""
    for section in _read_akn(content).sections:
        if not _keep(section.text) and re.fullmatch(
            r"(?:\d+\.\s*)?ARTICOLO ABROGATO(?:\s+DA\w*\s+.+)?\.?", section.text, re.I
        ):
            yield section
