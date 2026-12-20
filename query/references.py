"""Explicit article references in a question ("art. 1453 c.c.") -> (code slug | None, article)."""

from __future__ import annotations

import re

_SUFFIXES = "bis|ter|quater|quinquies|sexies|septies|octies|novies|decies"
_ARTICLE = re.compile(rf"\bart(?:icolo|t?\.)?\s*(\d+)(?:[\s-]*({_SUFFIXES})\b)?", re.IGNORECASE)

_ALIASES = {
    "cost.": "cost",
    "costituzione": "cost",
    "c.p.c.": "cpc",
    "cpc": "cpc",
    "codice di procedura civile": "cpc",
    "c.c.": "cc",
    "cod. civ.": "cc",
    "codice civile": "cc",
    "c.p.": "cp",
    "cod. pen.": "cp",
    "codice penale": "cp",
    "codice del consumo": "consumo",
    "codice privacy": "privacy",
    "codice della privacy": "privacy",
    "codice in materia di protezione dei dati personali": "privacy",
    "gdpr italiano": "privacy",
    "cad": "cad",
    "codice dell'amministrazione digitale": "cad",
    "codice amministrazione digitale": "cad",
    "codice della strada": "strada",
    "cds": "strada",
}
# Longest first, so "c.p.c." wins over "c.p."; word boundaries keep "cad" out of "cadere".
_CODE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(a) for a in sorted(_ALIASES, key=len, reverse=True))
    + r")(?!\w)",
    re.IGNORECASE,
)
_CODE_WINDOW = 40  # a code alias binds to the article it starts within this many characters after


def parse_refs(question: str) -> list[tuple[str | None, str]]:
    matches = list(_ARTICLE.finditer(question))
    refs = []
    for i, m in enumerate(matches):
        # The window stops at the next article, so "art. 1 e art. 2 c.c." binds c.c. to 2 only.
        stop = matches[i + 1].start() if i + 1 < len(matches) else len(question)
        alias = _CODE.search(question[m.end() : stop])
        code = None
        if alias and alias.start() <= _CODE_WINDOW:  # the alias must start within the window
            code = _ALIASES[alias.group().lower()]
        refs.append((code, (m.group(1) + (m.group(2) or "")).lower()))
    return refs
