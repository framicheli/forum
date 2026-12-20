from django.db import migrations

COLLECTIONS = [
    # slug, name, language, public, source_uri prefix
    ("codici", "Codici italiani", "italian", True, "normattiva:"),
    ("uploads", "Uploads", "english", False, ""),
]


def backfill(apps, schema_editor):
    Collection = apps.get_model("documents", "Collection")
    Document = apps.get_model("documents", "Document")
    for slug, name, language, public, prefix in COLLECTIONS:
        collection, _ = Collection.objects.get_or_create(
            slug=slug, defaults={"name": name, "language": language, "public": public}
        )
        # "uploads" has an empty prefix: it takes whatever is still unassigned (runs last).
        Document.objects.filter(collection__isnull=True, source_uri__startswith=prefix).update(
            collection=collection
        )


def unassign(apps, schema_editor):
    apps.get_model("documents", "Document").objects.update(collection=None)
    apps.get_model("documents", "Collection").objects.all().delete()


class Migration(migrations.Migration):
    dependencies = [("documents", "0004_collections")]

    operations = [migrations.RunPython(backfill, unassign)]
