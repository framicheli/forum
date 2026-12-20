from django.db import migrations


def retry_legal_collection(apps, schema_editor):
    # Strict refusal rejected long but correct answers over one uncited paragraph; one stricter
    # regeneration first recovers them (refused only if the retry is still uncited).
    apps.get_model("documents", "Collection").objects.filter(
        slug="codici", grounding_policy="refuse"
    ).update(grounding_policy="retry")


def back_to_refuse(apps, schema_editor):
    apps.get_model("documents", "Collection").objects.filter(
        slug="codici", grounding_policy="retry"
    ).update(grounding_policy="refuse")


class Migration(migrations.Migration):
    dependencies = [("documents", "0017_backupstatus_collection_grounding_policy")]
    operations = [migrations.RunPython(retry_legal_collection, back_to_refuse)]
