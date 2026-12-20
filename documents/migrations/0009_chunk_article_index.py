from django.contrib.postgres.operations import AddIndexConcurrently
from django.db import migrations, models


class Migration(migrations.Migration):
    atomic = False  # CREATE INDEX CONCURRENTLY: no write lock on the populated table

    dependencies = [
        ('documents', '0008_chunk_article'),
    ]

    operations = [
        AddIndexConcurrently(
            model_name='chunk',
            index=models.Index(fields=['article'], name='chunk_article_idx'),
        ),
    ]
