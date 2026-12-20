from django.contrib.postgres.indexes import GinIndex
from django.contrib.postgres.operations import AddIndexConcurrently
from django.db import migrations


class Migration(migrations.Migration):
    atomic = False  # CREATE INDEX CONCURRENTLY: no write lock on the populated table

    dependencies = [
        ('documents', '0006_chunk_search_vector'),
    ]

    operations = [
        AddIndexConcurrently(
            model_name='chunk',
            index=GinIndex(fields=['search_vector'], name='chunk_search_gin'),
        ),
    ]
