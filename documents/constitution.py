"""Validate Normattiva's Constitution detail responses before indexing any text."""

import json
import re
from dataclasses import asdict
from datetime import date

import httpx
from bs4 import BeautifulSoup

from .parsing import ParsedDocument, ParseError, Section

_DETAIL = "https://api.normattiva.it/t/normattiva.api/bff-opendata/v1/api/v1/atto/dettaglio-atto"

_PROVISIONS = [
    "I",
    "II",
    "III",
    "IV",
    "V",
    "VI",
    "VII",
    "VIII",
    "IX",
    "X",
    "XI",
    "XII",
    "XIII",
    "XIV",
    "XV",
    "XVI",
    "XVII",
    "XVIII",
]
_TITLES = (
    (28, "I - Rapporti civili"),
    (34, "II - Rapporti etico-sociali"),
    (47, "III - Rapporti economici"),
    (54, "IV - Rapporti politici"),
    (82, "I - Il Parlamento"),
    (91, "II - Il Presidente della Repubblica"),
    (100, "III - Il Governo"),
    (113, "IV - La Magistratura"),
    (133, "V - Le Regioni, le Province, i Comuni"),
    (139, "VI - Garanzie costituzionali"),
)


def _headings(number: int) -> list[str]:
    if number <= 12:
        return ["Principi fondamentali", f"Art. {number}"]
    part = (
        "Parte I - Diritti e doveri dei cittadini"
        if number <= 54
        else "Parte II - Ordinamento della Repubblica"
    )
    title = next(label for last, label in _TITLES if number <= last)
    return [part, f"Titolo {title}", f"Art. {number}"]


def _date(value: object) -> date:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{8}", value):
        raise ParseError("Missing or invalid article validity date")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ParseError("Invalid article validity date") from exc


def parse_article(
    payload: object,
    number: int,
    as_of: date,
    *,
    provision: bool = False,
    notes: dict[str, list[str]] | None = None,
    reviewed_on: date | None = None,
) -> Section | None:
    """Return None only for a confirmed whole-article repeal, never a missing response."""
    if not 1 <= number <= (len(_PROVISIONS) if provision else 139):
        raise ParseError("Unknown constitutional entry")
    if not isinstance(payload, dict) or payload.get("success") is not True:
        raise ParseError("Unsuccessful Normattiva response")
    data = payload.get("data")
    act = data.get("atto") if isinstance(data, dict) else None
    if (
        not isinstance(act, dict)
        or act.get("tipoProvvedimentoCodice") != "COS"
        or (act.get("annoGU"), act.get("meseGU"), act.get("giornoGU"), act.get("numeroGU"))
        != (1947, 12, 27, 298)
    ):
        raise ParseError("Wrong Constitution gazette identity")
    start = _date(act.get("articoloDataInizioVigenza"))
    end = act.get("articoloDataFineVigenza")
    if not start <= (reviewed_on or as_of) <= as_of or (end != "99999999" and _date(end) < as_of):
        raise ParseError("Article outside requested validity interval")
    html = act.get("articoloHtml")
    if not isinstance(html, str):
        raise ParseError("Missing article HTML")
    soup = BeautifulSoup(html, "html.parser")
    bodies = soup.select(".art-just-text-akn, .attachment-just-text")
    expected = "attachment-just-text" if provision else "art-just-text-akn"
    if len(bodies) != 1 or expected not in bodies[0].get_attribute_list("class"):
        raise ParseError("Unexpected article body")
    body = bodies[0]
    anchor = f":1~art{number}" if provision else f"~art{number}"
    # Editorial updates can limit legal effects (notably XIII); retain them for review.
    for note in soup.select(".art_aggiornamento-akn"):
        if notes is not None:
            notes.setdefault(anchor, []).append(" ".join(note.get_text(" ").split()))
        note.decompose()
    # Only <br> ends a paragraph; amendments can span indented HTML lines.
    for br in body.find_all("br"):
        br.replace_with("\u2029")
    text = re.sub(r"\(\(\s*(?:\d+|(?:\.\s*){3})\s*\)\)", "", body.get_text())
    text = text.replace("((", "").replace("))", "")
    lines = [
        re.sub(r" +([.,;:])", r"\1", " ".join(line.split()))
        for line in text.split("\u2029")
        if line.strip()
    ]
    if provision:
        roman = _PROVISIONS[number - 1]
        if lines and lines[0] == "DISPOSIZIONI TRANSITORIE E FINALI":
            lines.pop(0)
        if not lines or lines.pop(0) != roman:
            raise ParseError("Wrong transitional provision")
        headings = ["Disposizioni transitorie e finali", roman]
    else:
        labels = soup.select(".article-num-akn")
        if (
            len(labels) != 1
            or labels[0].get("id") != f"art_{number}"
            or labels[0].get_text(strip=True) != f"Art. {number}"
        ):
            raise ParseError("Wrong constitutional article")
        if (
            body.select_one(".art_abrogato-akn")
            and len(lines) == 1
            and lines[0].startswith("ARTICOLO ABROGATO ")
        ):
            return None
        headings = _headings(number)
    lines = [line for line in lines if not line.startswith("COMMA ABROGATO ")]
    if not lines:
        raise ParseError("Empty constitutional entry")
    return Section(headings, "\n\n".join(lines), anchor, "" if provision else str(number))


URN = "urn:nir:stato:costituzione:1947-12-27"
TITLE = "Costituzione della Repubblica Italiana"


def snapshot(doc: ParsedDocument, notes: dict[str, list[str]]) -> bytes:
    """Keep the review notes in the source fingerprint, not in the statutory text."""
    return json.dumps({**asdict(doc), "notes": notes}, ensure_ascii=False, sort_keys=True).encode()


def parse_snapshot(content: bytes) -> ParsedDocument:
    try:
        data = json.loads(content)
        return ParsedDocument(data["title"], [Section(**row) for row in data["sections"]])
    except (ValueError, KeyError, TypeError) as exc:
        raise ParseError("Invalid Constitution snapshot") from exc


def fetch_constitution(
    client: httpx.Client, as_of: date, *, reviewed_on: date | None = None
) -> tuple[ParsedDocument, dict[str, list[str]]]:
    """Fetch current text for review. The date checks validity, not historical lookup."""
    doc = ParsedDocument(TITLE)
    notes: dict[str, list[str]] = {}
    for provision, count in ((False, 139), (True, len(_PROVISIONS))):
        for number in range(1, count + 1):
            params = {
                "dataGU": "1947-12-27",
                "codiceRedazionale": "047U0001",
                "idArticolo": number,
                "flagTipoArticolo": "1" if provision else "0",
            }
            with client.stream(
                "POST", _DETAIL, json=params, follow_redirects=False, timeout=15
            ) as response:
                response.raise_for_status()
                raw = bytearray()
                for block in response.iter_bytes():
                    if len(raw) + len(block) > 1024 * 1024:
                        raise ParseError("Constitution article exceeds 1 MiB")
                    raw.extend(block)
            try:
                section = parse_article(
                    json.loads(raw),
                    number,
                    as_of,
                    provision=provision,
                    notes=notes,
                    reviewed_on=reviewed_on,
                )
            except ValueError as exc:
                raise ParseError(
                    f"Invalid Constitution entry {provision=}, {number=}: {exc}"
                ) from exc
            if section is not None:
                doc.sections.append(section)
    return doc, notes
