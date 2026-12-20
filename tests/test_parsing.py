import pytest

from documents.parsing import ParseError, make_anchor, parse

RST = """\
==========================
``Statute`` API reference
==========================

.. currentmodule:: legal.acts

Intro that links to :doc:`the acts guide </acts>`.

.. _when_statutes-are-evaluated:

When ``Statute``\\s are evaluated
=================================

Iterating evaluates it. Use :meth:`~Statute.exists` to check
for results and :class:`legal.acts.Article` for complex lookups, see
:ref:`the lookup docs
<field-lookups>`.

``find_article()``
--------------------

.. method:: find_article(*fields)

.. versionchanged:: 6.0

    Something changed.

Here's an example::

    e = find_article("cc", 5)
    print(``not a literal``)

.. toctree::
   :maxdepth: 1

   hidden/page

.. note::

    Be careful.
"""


def test_rst_headings_anchors_and_title():
    doc = parse(RST.encode(), "rst")
    assert doc.title == "Statute API reference"
    paths = [s.heading_path for s in doc.sections]
    assert paths == [
        "Statute API reference",
        "Statute API reference > When Statutes are evaluated",
        "Statute API reference > When Statutes are evaluated > find_article()",
    ]
    anchors = [s.anchor for s in doc.sections]
    # Title has no anchor; explicit label wins; otherwise Sphinx-style slug.
    assert anchors == ["", "when-statutes-are-evaluated", "find-article"]


def test_rst_inline_markup_is_cleaned_including_multiline_roles():
    doc = parse(RST.encode(), "rst")
    intro, evaluated, _ = (s.text for s in doc.sections)
    assert intro == "Intro that links to the acts guide."
    assert "`exists`" in evaluated
    assert "`legal.acts.Article`" in evaluated
    assert "the lookup docs" in evaluated and ":ref:" not in evaluated


def test_rst_directives_keep_signatures_and_code_verbatim():
    select = parse(RST.encode(), "rst").sections[-1].text
    assert select.startswith("find_article(*fields)")
    assert "Changed in version 6.0." in select
    assert "Here's an example:" in select
    assert '    e = find_article("cc", 5)' in select
    assert "``not a literal``" in select  # code is not touched by inline cleanup
    assert "hidden/page" not in select and "maxdepth" not in select
    assert "Note:" in select and "Be careful." in select


def test_markdown_sections_ignore_headings_in_code_fences():
    md = b"# Title\n\nIntro\n\n## Setup\n\n```bash\n# not a heading\npip install x\n```\n"
    doc = parse(md, "markdown")
    assert doc.title == "Title"
    assert [s.heading_path for s in doc.sections] == ["Title", "Title > Setup"]
    assert "# not a heading" in doc.sections[1].text
    assert doc.sections[1].anchor == "setup"


def test_html_uses_heading_ids_and_skips_navigation():
    html = b"""<html><head><title>Page</title></head><body>
    <nav><p>Menu</p></nav>
    <main><h1>Guide</h1><p>Hello <b>world</b>.</p>
    <h2 id="install">Install</h2><ul><li><p>Step one</p></li></ul><pre>x = 1\ny = 2</pre></main>
    </body></html>"""
    doc = parse(html, "html")
    assert doc.title == "Page"
    assert "Menu" not in " ".join(s.text for s in doc.sections)
    install = doc.sections[-1]
    assert install.heading_path == "Guide > Install"
    assert install.anchor == "install"
    assert install.text == "Step one\n\nx = 1\ny = 2"


def test_empty_document_is_a_parse_error():
    with pytest.raises(ParseError):
        parse(b".. toctree::\n\n   a\n   b\n", "rst")


def test_make_anchor_matches_docutils():
    assert make_anchor("find_article()") == "find-article"
    assert make_anchor("2. Écrire des vues") == "ecrire-des-vues"


def test_html_keeps_text_in_leaf_divs_and_headers_inside_articles():
    html = (
        b"<html><body><header>Site nav</header><article><header><h1 id='t'>Title</h1></header>"
        b"<div>Div text.</div><div><p>Para text.</p></div></article></body></html>"
    )
    doc = parse(html, "html")
    assert doc.title == "Title"
    assert "Div text." in doc.sections[0].text and "Para text." in doc.sections[0].text
    assert doc.sections[0].text.count("Para text.") == 1
    assert "Site nav" not in doc.sections[0].text


def test_malformed_pdf_is_a_parse_error():
    # Well-formed structure, broken content stream: pypdf raises AssertionError (not PdfReadError).
    stream = b"BT /F1 12 Tf [ (a) 1 0 R Tj ET ((( "
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf, offsets = b"%PDF-1.4\n", []
    for n, obj in enumerate(objs, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n%s\nendobj\n" % (n, obj)
    xref = b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    pdf += xref + b"trailer << /Root 1 0 R /Size 6 >>\nstartxref\n%d\n%%%%EOF" % len(pdf)
    with pytest.raises(ParseError):
        parse(pdf, "pdf")


def test_cp1252_text_is_decoded():
    assert "“quoted”" in parse(b"\x93quoted\x94", "text").sections[0].text


def test_html_div_wrapping_a_heading_is_not_a_leaf_block():
    html = b"<main><h1>T</h1><div><h2>Sub</h2>Body words here</div><p>After.</p></main>"
    doc = parse(html, "html")
    assert [s.heading_path for s in doc.sections] == ["T > Sub"]
    assert all("Sub" not in s.text for s in doc.sections)
