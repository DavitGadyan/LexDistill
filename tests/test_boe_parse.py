from legal_distill.corpus.boe import chunk_articles, parse_articles, render_chunk

XML = """<?xml version="1.0" encoding="utf-8"?><response><data><texto>
<bloque id="a1" tipo="precepto" titulo="Artículo 1">
 <version id_norma="X" fecha_publicacion="20200101" fecha_vigencia="20200101"><p class="articulo">Artículo 1. Objeto.</p><p>Texto antiguo.</p></version>
 <version id_norma="X" fecha_publicacion="20250101" fecha_vigencia="20250101"><p class="articulo">Artículo 1. Objeto.</p><p>Texto vigente.</p><p>Redacción anterior:</p><p>Texto antiguo.</p></version>
 <version id_norma="X" fecha_publicacion="20300101" fecha_vigencia="20300101"><p>Texto futuro.</p></version>
</bloque>
<bloque id="a2" tipo="precepto" titulo="Artículo 2">
 <version id_norma="X" fecha_publicacion="20250101" fecha_vigencia="20250101"><p class="articulo">Artículo 2. Derogado.</p><p>(Sin contenido)</p></version>
</bloque>
<bloque id="pre" tipo="preambulo" titulo="Preámbulo"><version id_norma="X" fecha_vigencia="20200101"><p>Preámbulo</p></version></bloque>
</texto></data></response>"""


def test_latest_in_force_version_and_repeal_filter():
    arts = parse_articles(XML, "X", "2026-11-28")
    assert [a.title for a in arts] == ["Artículo 1"]
    assert "Texto vigente." in arts[0].text
    assert "antiguo" not in arts[0].text and "futuro" not in arts[0].text


def test_chunking_keeps_text():
    arts = parse_articles(XML, "X", "2026-11-28")
    chunks = chunk_articles(arts, 50)
    assert render_chunk(chunks[0]).startswith("Artículo 1. Objeto.")
