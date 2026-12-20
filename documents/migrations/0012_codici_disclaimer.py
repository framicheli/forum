from django.db import migrations

DISCLAIMER = (
    "Risposta generata automaticamente sul testo vigente indicato; "
    "non costituisce consulenza legale."
)


def set_disclaimer(apps, schema_editor):
    apps.get_model("documents", "Collection").objects.filter(slug="codici", disclaimer="").update(
        disclaimer=DISCLAIMER
    )


class Migration(migrations.Migration):
    dependencies = [("documents", "0011_document_valid_as_of")]

    operations = [migrations.RunPython(set_disclaimer, migrations.RunPython.noop)]
