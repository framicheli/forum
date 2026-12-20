from django.db import migrations

# seed_normattiva.CODES, as source_uri -> slug (hardcoded: migrations must not import app code).
SLUGS = {
    "normattiva:urn:nir:stato:regio.decreto:1942-03-16;262": "cc",
    "normattiva:urn:nir:stato:regio.decreto:1930-10-19;1398": "cp",
    "normattiva:urn:nir:stato:regio.decreto:1940-10-28;1443": "cpc",
    "normattiva:urn:nir:stato:decreto.legislativo:2005-09-06;206": "consumo",
    "normattiva:urn:nir:stato:decreto.legislativo:2003-06-30;196": "privacy",
    "normattiva:urn:nir:stato:decreto.legislativo:2005-03-07;82": "cad",
    "normattiva:urn:nir:stato:decreto.legislativo:1992-04-30;285": "strada",
}


def backfill(apps, schema_editor):
    Document = apps.get_model("documents", "Document")
    for uri, slug in SLUGS.items():
        Document.objects.filter(source_uri=uri, code="").update(code=slug)


class Migration(migrations.Migration):
    dependencies = [("documents", "0009_chunk_article_index")]

    operations = [migrations.RunPython(backfill, migrations.RunPython.noop)]
