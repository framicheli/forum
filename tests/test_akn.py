import base64

import pytest

from documents.akn import _commi, _paragraphs, akn_urn
from documents.parsing import ParseError, parse

# Mirrors Normattiva's "article" layout (privacy code, CAD, consumo, strada): structured
# articles and commi, (( )) amendment markers, a marker-only paragraph, an abrogated article.
ARTICLES_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<akomaNtoso xmlns="http://docs.oasis-open.org/legaldocml/ns/akn/3.0"
            xmlns:nrdfa="http://www.normattiva.it/rdfa/">
  <act name="monovigente">
    <meta><identification source=""><FRBRWork>
      <FRBRalias name="urn:nir" value="urn:nir:stato:decreto.legislativo:2003-06-30;196"/>
      <preservation><nrdfa:eli>
        <nrdfa:span content="Codice di prova. (003G0218)  " property="eli:title"/>
      </nrdfa:eli></preservation>
    </FRBRWork></identification></meta>
    <body>
      <chapter eId="chp_I"><num>PARTE I</num><heading>DISPOSIZIONI GENERALI</heading>
        <article eId="art_1">
          <num>Art. 1.</num>
          <heading>Finalita' ed oggetto</heading>
          <paragraph eId="art_1__para_1"><num>1.</num>
            <content><p>Il presente codice
              disciplina il trattamento dei dati.</p></content></paragraph>
          <paragraph eId="art_1__para_2"><num>2.</num>
            <content><p>Si applica ((anche)) ai dati pubblici.</p></content></paragraph>
          <paragraph eId="art_1__para_3"><num>3.</num>
            <content><p>((COMMA ABROGATO DAL D.LGS. 10 AGOSTO 2018, N. 101.))</p></content>
          </paragraph>
          <paragraph><content><p>-------------
            AGGIORNAMENTO (48) Il D.Lgs. 10 agosto 2018, n. 101 ha disposto la modifica.
          </p></content></paragraph>
        </article>
        <article eId="art_2-quinquies">
          <num>Art. 2-quinquies.</num>
          <heading><ins eId="ins_17">(( (Consenso del minore). ))</ins></heading>
          <paragraph><content><p>((</p></content></paragraph>
          <paragraph eId="art_2-quinquies__para_1"><num>1.</num>
            <content><p>Il minore che ha compiuto i quattordici anni puo' esprimere il
              consenso.</p></content></paragraph>
          <paragraph><content><p>))</p></content></paragraph>
        </article>
        <article eId="art_3">
          <num>Art. 3.</num>
          <paragraph><content><p>((ARTICOLO ABROGATO DAL D.LGS. 10 AGOSTO 2018, N. 101))</p>
          </content></paragraph>
        </article>
      </chapter>
    </body>
  </act>
</akomaNtoso>
"""

# Mirrors the "attachment" layout of the old royal-decree codes (c.c., c.p., c.p.c.): the body
# is the approving decree; each code article is an attachment with flat, blank-line text.
ATTACHMENTS_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<akomaNtoso xmlns="http://docs.oasis-open.org/legaldocml/ns/akn/3.0"
            xmlns:nrdfa="http://www.normattiva.it/rdfa/">
  <act name="monovigente">
    <meta><identification source=""><FRBRWork>
      <FRBRalias name="urn:nir" value="urn:nir:stato:regio.decreto:1942-03-16;262"/>
      <preservation><nrdfa:eli>
        <nrdfa:span content="Approvazione del testo del Codice civile. (042U0262)  "
                    property="eli:title"/>
      </nrdfa:eli></preservation>
    </FRBRWork></identification></meta>
    <body>
      <article eId="art_1"><num>Art. 1.</num>
        <paragraph><content><p>E' approvato il testo del codice civile.</p></content></paragraph>
      </article>
    </body>
    <attachments>
      <attachment><doc name="Disposizioni sulla legge in generale-art. 12"><mainBody>
        <paragraph><content><p> Art. 12. \n \n (Interpretazione della legge). \n \n \
Nell'applicare la legge non si puo' ad essa attribuire altro senso. \n \n</p></content>
        </paragraph></mainBody></doc></attachment>
      <attachment><doc name="CODICE CIVILE-art. 1453"><mainBody>
        <paragraph><content><p> Art. 1453. \n \n \
(Risolubilita' del contratto per inadempimento). \n \n \
Nei contratti con prestazioni corrispettive, quando uno dei contraenti non adempie le sue \
obbligazioni, l'altro puo' a sua scelta chiedere l'adempimento o la risoluzione. \n \n \
La risoluzione puo' essere domandata anche quando il giudizio e' stato promosso. \n \n</p>
        </content></paragraph></mainBody></doc></attachment>
      <attachment><doc name="CODICE CIVILE-art. 734 bis"><mainBody>
        <paragraph><content><p> Art. 734 bis. \n \n Testo dell'articolo bis. \n</p></content>
        </paragraph></mainBody></doc></attachment>
      <attachment><doc name="CODICE CIVILE-art. 155-sexies"><mainBody>
        <paragraph><content><p> Art. 155-sexies. \n((ARTICOLO ABROGATO DAL D.LGS. 28 DICEMBRE \
2013, N. 154))\n</p></content></paragraph></mainBody></doc></attachment>
      <attachment><doc name="Allegato I"><mainBody>
        <paragraph><content><p>Tabella</p></content></paragraph></mainBody></doc></attachment>
    </attachments>
  </act>
</akomaNtoso>
"""


def test_article_layout_sections_and_anchors():
    doc = parse(ARTICLES_XML.encode(), "akn")
    assert doc.title == "Codice di prova."  # redactional code stripped
    assert [s.anchor for s in doc.sections] == ["~art1", "~art2quinquies"]
    assert [s.article for s in doc.sections] == ["1", "2quinquies"]
    assert doc.sections[0].headings == ["PARTE I", "Art. 1 (Finalita' ed oggetto)"]
    assert doc.sections[1].headings == ["PARTE I", "Art. 2-quinquies (Consenso del minore)"]
    assert doc.sections[0].text == (
        "1. Il presente codice disciplina il trattamento dei dati.\n\n"
        "2. Si applica anche ai dati pubblici."
    )


def test_abrogated_and_marker_only_content_is_dropped():
    doc = parse(ARTICLES_XML.encode(), "akn")
    assert all("((" not in s.text and "))" not in s.text for s in doc.sections)
    assert "~art3" not in [s.anchor for s in doc.sections]
    assert doc.sections[1].text == (
        "1. Il minore che ha compiuto i quattordici anni puo' esprimere il consenso."
    )


def test_attachment_layout_uses_group_position_as_annex():
    doc = parse(ATTACHMENTS_XML.encode(), "akn")
    # The approving decree's own article stays (it links to the act, without annex).
    assert [s.anchor for s in doc.sections] == ["~art1", ":1~art12", ":2~art1453", ":2~art734bis"]
    assert doc.sections[1].headings == [
        "Disposizioni sulla legge in generale",
        "Art. 12 (Interpretazione della legge)",
    ]
    assert doc.sections[2].headings == [
        "CODICE CIVILE",
        "Art. 1453 (Risolubilita' del contratto per inadempimento)",
    ]
    assert doc.sections[3].headings == ["CODICE CIVILE", "Art. 734 bis"]
    # "Art. N." and rubrica lines removed; commi kept as paragraphs.
    assert doc.sections[2].text.startswith("Nei contratti con prestazioni")
    assert "\n\nLa risoluzione puo' essere domandata" in doc.sections[2].text
    assert doc.sections[3].text == "Testo dell'articolo bis."


@pytest.mark.parametrize("separator", ["- art. ", " - art. "])
def test_attachment_name_separator_variants(separator):
    xml = ATTACHMENTS_XML.replace("-art. ", separator)
    doc = parse(xml.encode(), "akn")
    assert [s.anchor for s in doc.sections] == ["~art1", ":1~art12", ":2~art1453", ":2~art734bis"]
    assert doc.sections[2].headings[0] == "CODICE CIVILE"


@pytest.mark.parametrize("line", ["Art. 155-sexies \n\n", "Art. 314/2. \n\n", "Art. 9 bis.\n"])
def test_abrogated_article_line_variants_are_dropped(line):
    xml = ATTACHMENTS_XML.replace("Art. 155-sexies. \n", line)
    assert len(parse(xml.encode(), "akn").sections) == 4


def test_provision_abrogated_as_a_whole_is_dropped():
    xml = ARTICLES_XML.replace("Si applica ((anche)) ai dati pubblici.", "x").replace(
        "((ARTICOLO ABROGATO", "((PROVVEDIMENTO ABROGATO"
    )
    assert "~art3" not in [s.anchor for s in parse(xml.encode(), "akn").sections]


def test_annexes_of_a_code_in_the_body_link_to_the_act():
    annex = """<attachments><attachment><doc name="Allegato A.1 Regole deontologiche-art. 1">
      <mainBody><paragraph><content><p> Art. 1. \n\n Regola deontologica.</p></content>
      </paragraph></mainBody></doc></attachment></attachments>"""
    doc = parse(ARTICLES_XML.replace("</body>", "</body>" + annex).encode(), "akn")
    assert [s.anchor for s in doc.sections] == ["~art1", "~art2quinquies", ""]
    assert doc.sections[2].headings == ["Allegato A.1 Regole deontologiche", "Art. 1"]


@pytest.mark.parametrize(
    "header",
    [
        "Art. 1453 (Risolubilita' del contratto per inadempimento). \n \n Nei",
        "Art. 1453 (Risolubilita' del contratto per inadempimento). Nei",
    ],
)
def test_rubrica_on_the_article_line(header):
    original = "Art. 1453. \n \n (Risolubilita' del contratto per inadempimento). \n \n Nei"
    assert original in ATTACHMENTS_XML
    doc = parse(ATTACHMENTS_XML.replace(original, header).encode(), "akn")
    section = next(s for s in doc.sections if s.anchor == ":2~art1453")
    assert section.headings[1] == "Art. 1453 (Risolubilita' del contratto per inadempimento)"
    assert section.text.startswith("Nei contratti con prestazioni")


def test_article_text_inside_heading_is_kept():
    # Normattiva sometimes puts a whole inserted article in <heading>, with no <paragraph>.
    article = """<article eId="art_22-bis"><num>Art. 22-bis.</num><heading><ins>(( (Pubblicita'
      ingannevole delle tariffe). 1. E' considerata ingannevole la pubblicita'.))</ins></heading>
      </article>"""
    doc = parse(ARTICLES_XML.replace("</chapter>", article + "</chapter>").encode(), "akn")
    section = next(s for s in doc.sections if s.anchor == "~art22bis")
    assert section.headings == ["PARTE I", "Art. 22-bis (Pubblicita' ingannevole delle tariffe)"]
    assert section.text == "1. E' considerata ingannevole la pubblicita'."


def test_base64_encoded_file_is_decoded():
    encoded = base64.b64encode(ARTICLES_XML.encode())
    assert parse(encoded, "akn") == parse(ARTICLES_XML.encode(), "akn")


def test_urn_is_read_from_frbr_alias():
    assert akn_urn(ATTACHMENTS_XML.encode()) == "urn:nir:stato:regio.decreto:1942-03-16;262"
    assert akn_urn(base64.b64encode(ARTICLES_XML.encode())).endswith("2003-06-30;196")


@pytest.mark.parametrize(
    "content",
    [b"<akomaNtoso><broken", b"not base64 and not xml!", b"<akomaNtoso/>"],
)
def test_invalid_or_empty_documents_raise_parse_error(content):
    with pytest.raises(ParseError):
        parse(content, "akn")


def test_dtd_and_entity_declarations_are_rejected():
    hostile = b'<!DOCTYPE x [<!ENTITY a "expanded">]><akomaNtoso><body>&a;</body></akomaNtoso>'
    with pytest.raises(ParseError, match="DTD/entity"):
        parse(hostile, "akn")


HIERARCHY_XML = """\
<akomaNtoso xmlns="http://docs.oasis-open.org/legaldocml/ns/akn/3.0"><act>
<meta><identification><FRBRWork>
<FRBRalias name="urn:nir" value="urn:nir:stato:decreto.legislativo:2099-01-01;3"/>
</FRBRWork></identification></meta>
<body>
  <book><num>Libro  IV</num><heading>DELLE OBBLIGAZIONI</heading>
    <title><num>Titolo II</num><heading>TITOLO II ... <br/> ((TITOLO ABROGATO))</heading>
      <chapter><num>-</num>
        <article eId="art_1453"><num>Art. 1453.</num><heading>Risoluzione</heading>
          <paragraph><content><p>Testo dell'articolo.</p></content></paragraph></article>
      </chapter>
    </title>
    <article eId="art_1500"><num>Art. 1500.</num>
      <paragraph><content><p>Fuori dal titolo.</p></content></paragraph></article>
  </book>
  <article eId="art_1600"><num>Art. 1600.</num>
    <paragraph><content><p>Fuori dal libro.</p></content></paragraph></article>
</body></act></akomaNtoso>"""


def test_article_heading_path_includes_book_and_title_numbers():
    doc = parse(HIERARCHY_XML.encode(), "akn")
    # Only the num of each wrapper (whitespace folded, empty ones skipped), article last.
    assert [s.headings for s in doc.sections] == [
        ["Libro IV", "Titolo II", "Art. 1453 (Risoluzione)"],
        ["Libro IV", "Art. 1500"],
        ["Art. 1600"],
    ]
    assert [s.article for s in doc.sections] == ["1453", "1500", "1600"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("non deve eccedere i tre mesi.(111) (112a) ((273))", "non deve eccedere i tre mesi."),
        ("successive modificazioni;(54)((55)) in caso di", "successive modificazioni; in caso di"),
        ("di questo capo (67) (72) (123) (129) e oltre", "di questo capo e oltre"),
        # The sentence ends inside an amendment: "))" sits between the stop and the note.
        ("sara' giudicato in assenza.)) (272)", "sara' giudicato in assenza."),
        # (( )) around real text is an amendment marker: the number stays.
        (
            "negli articoli 123, 134 e ((734)), per un tempo",
            "negli articoli 123, 134 e 734, per un tempo",
        ),
        (
            "della Raccomandazione R (87) 15 del Consiglio",
            "della Raccomandazione R (87) 15 del Consiglio",
        ),
        ("Raccomandazione R(97)5 adottata", "Raccomandazione R(97)5 adottata"),
        # c.p.c. art. 7: "((" opens an amended list item "1)"; the item number stays.
        (
            "qualunque ne sia il valore: ((1) per le cause relative ad apposizione di termini",
            "qualunque ne sia il valore: 1) per le cause relative ad apposizione di termini",
        ),
        # D.Lgs. 66/2010 staffing tables: the amended value after a colon stays, its notes go.
        ("colonnelli: ((752)). (110) ((138))", "colonnelli: 752."),
        ("ispettori: ((315));", "ispettori: 315;"),
    ],
)
def test_footnote_markers_are_stripped(text, expected):
    assert _paragraphs(text)[0] == expected


def test_editorial_note_inside_a_comma_is_cut():
    # Codice della strada art. 46: the note shares the last comma's <p>, after blank lines.
    paras = [
        "1. Ai fini delle norme del presente codice, si intendono per veicoli tutte le macchine.",
        "b) le macchine per uso di invalidi, anche se asservite da motore. ---------------- "
        "AGGIORNAMENTO (4) Il D.Lgs. 28 giugno 1993, n. 214 ha disposto (con l'art. 1, comma 1)",
        "che le disposizioni del titolo III si applicano dal 1 ottobre 1993.",
    ]
    assert _commi(paras) == (
        "1. Ai fini delle norme del presente codice, si intendono per veicoli tutte le macchine."
        "\n\nb) le macchine per uso di invalidi, anche se asservite da motore."
    )


def test_dash_ruled_table_inside_a_comma_is_kept():
    # A DPR table drawn with dash rules: no note follows the rule, so nothing is cut.
    para = (
        "2. Le classifiche sono stabilite secondo i seguenti livelli di importo: "
        "---------------------------------- I - fino a euro 258.000 "
        "---------------------------------- II - fino a euro 516.000"
    )
    assert _commi([para, "3. Comma successivo."]) == para + "\n\n3. Comma successivo."
