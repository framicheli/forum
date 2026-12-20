import json
from datetime import date

import httpx
import pytest

from documents.constitution import fetch_constitution, parse_article
from documents.parsing import ParseError

AS_OF = date(2026, 12, 18)


def response(html, **fields):
    return {
        "success": True,
        "data": {
            "atto": {
                "tipoProvvedimentoCodice": "COS",
                "annoGU": 1947,
                "meseGU": 12,
                "giornoGU": 27,
                "numeroGU": 298,
                "articoloDataInizioVigenza": "19480101",
                "articoloDataFineVigenza": "99999999",
                "articoloHtml": html,
                **fields,
            }
        },
    }


def article(number, body):
    return (
        f'<h2 class="article-num-akn" id="art_{number}">Art. {number}</h2>'
        f'<span class="art-just-text-akn">{body}</span>'
    )


def test_amended_article_preserves_paragraphs_and_excludes_editorial_notes():
    html = article(
        9,
        'Ricerca.<br><div class="ins-akn">((Tutela la biodiversit&agrave;))</div> .'
        '<div class="art_aggiornamento-akn">Editorial note</div>',
    )
    section = parse_article(response(html, articoloDataInizioVigenza="20220309"), 9, AS_OF)
    assert section is not None
    assert section.text == "Ricerca.\n\nTutela la biodiversità."
    assert section.headings == ["Principi fondamentali", "Art. 9"]
    assert (section.article, section.anchor) == ("9", "~art9")


def test_inline_amendments_do_not_split_sentences():
    html = article(
        41,
        'Fini sociali \n<div class="ins-akn">((e ambientali))</div>\n . '
        '<div class="ins-akn">((20))</div><br>Testo \n<div class="ins-akn">(( . . . ))</div>\n .',
    )
    section = parse_article(response(html), 41, AS_OF)
    assert section and section.text == "Fini sociali e ambientali.\n\nTesto."


def test_constitution_preserves_article_and_provision_identity():
    first = parse_article(response(article(1, "Repubblica.")), 1, AS_OF)
    html = (
        '<span class="attachment-just-text">DISPOSIZIONI TRANSITORIE E FINALI<br>I<br>Stato.</span>'
    )
    provision = parse_article(response(html), 1, AS_OF, provision=True)
    assert first and first.article == "1" and first.anchor == "~art1"
    assert provision and not provision.article and provision.anchor == ":1~art1"
    assert provision.headings == ["Disposizioni transitorie e finali", "I"]
    assert provision.text == "Stato."
    with pytest.raises(ParseError):
        parse_article(response(html), 2, AS_OF, provision=True)


def test_repealed_paragraph_does_not_remove_surviving_text():
    html = article(125, "COMMA ABROGATO DALLA L. COSTITUZIONALE 18 OTTOBRE 2001, N. 3.<br>Testo.")
    section = parse_article(response(html), 125, AS_OF)
    assert section and section.text == "Testo."


def test_fetch_complete_snapshot_with_source_notes():
    def reply(request):
        data = json.loads(request.content)
        assert data["codiceRedazionale"] == "047U0001" and data["dataGU"] == "1947-12-27"
        number = data["idArticolo"]
        if data["flagTipoArticolo"] == "1":
            roman = [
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
            ][number - 1]
            html = f'<span class="attachment-just-text">{roman}<br>Testo.</span>'
            if number == 13:
                html += '<div class="art_aggiornamento-akn">Effetti esauriti.</div>'
        else:
            assert data["flagTipoArticolo"] == "0"
            html = article(number, "Testo.")
        return httpx.Response(200, json=response(html))

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        doc, notes = fetch_constitution(client, AS_OF)
    assert len({s.anchor for s in doc.sections}) == 157
    assert doc.sections[-1].anchor == ":1~art18"
    assert notes == {":1~art13": ["Effetti esauriti."]}


def test_review_date_cannot_predate_a_supplied_amendment():
    def reply(request):
        html = article(1, "Amended text")
        return httpx.Response(200, json=response(html, articoloDataInizioVigenza="20220309"))

    with (
        httpx.Client(transport=httpx.MockTransport(reply)) as client,
        pytest.raises(ParseError, match="validity interval"),
    ):
        fetch_constitution(client, AS_OF, reviewed_on=date(2021, 1, 1))


def test_incomplete_fetch_never_returns_a_partial_document():
    def reply(request):
        if json.loads(request.content)["idArticolo"] == 2:
            return httpx.Response(404)
        return httpx.Response(200, json=response(article(1, "Testo.")))

    with (
        httpx.Client(transport=httpx.MockTransport(reply)) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        fetch_constitution(client, AS_OF)


@pytest.mark.parametrize("content", [b"broken", b"x" * (1024 * 1024 + 1)])
def test_fetch_rejects_bad_json_and_oversized_entries(content):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=content))
    with httpx.Client(transport=transport) as client, pytest.raises(ParseError):
        fetch_constitution(client, AS_OF)


def test_only_confirmed_whole_article_repeal_is_skipped():
    body = (
        '<div class="ins-akn art_abrogato-akn">((ARTICOLO ABROGATO DALLA L. COSTITUZIONALE))</div>'
    )
    assert parse_article(response(article(115, body)), 115, AS_OF) is None
    with pytest.raises(ParseError):
        parse_article(response(article(115, "<br>")), 115, AS_OF)


@pytest.mark.parametrize(
    "fields",
    [
        {"tipoProvvedimentoCodice": "PLC"},
        {"numeroGU": 299},
        {"annoGU": 1948},
        {"articoloDataInizioVigenza": "20270101"},
        {"articoloDataFineVigenza": "20251231"},
        {"articoloDataFineVigenza": None},
        {"articoloDataInizioVigenza": "20260230"},
    ],
)
def test_rejects_unverified_identity_or_validity(fields):
    with pytest.raises(ParseError):
        parse_article(response(article(9, "Text"), **fields), 9, AS_OF)


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"success": False},
        {"success": True, "data": None},
        response(article(3, "Wrong article")),
        response(article(9, "First") + article(9, "Second")),
        response('<span class="attachment-just-text">IX<br>Wrong type</span>'),
        response(None),
    ],
)
def test_rejects_incomplete_or_mismatched_response(payload):
    with pytest.raises(ParseError):
        parse_article(payload, 9, AS_OF)
