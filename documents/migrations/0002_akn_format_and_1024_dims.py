"""Multilingual embeddings (bge-m3, 1024 dims) and the Akoma Ntoso format.

Vectors from the previous 768-d model can't be cast to 1024 dims and would be meaningless if
they could, so they are dropped first. Their documents are marked failed with a clear error:
`seed_normattiva` re-queues them automatically (status != ready), and
uploaded files need to be re-submitted.
"""

import pgvector.django.vector
from django.db import migrations, models


def drop_vectors_not_of(dims: int) -> migrations.RunSQL:
    sql = f"""
        UPDATE documents_document
           SET status = 'failed', chunk_count = 0, ingested_fingerprint = '',
               error = 'Embedding dimension changed to {dims}: re-seed or re-submit.'
         WHERE id IN (SELECT DISTINCT document_id FROM documents_chunk
                       WHERE vector_dims(embedding) <> {dims});
        DELETE FROM documents_chunk WHERE vector_dims(embedding) <> {dims};
    """
    return migrations.RunSQL(sql, reverse_sql=migrations.RunSQL.noop)


class Migration(migrations.Migration):
    dependencies = [
        ("documents", "0001_initial"),
    ]

    operations = [
        drop_vectors_not_of(1024),
        migrations.AlterField(
            model_name="chunk",
            name="embedding",
            field=pgvector.django.vector.VectorField(dimensions=1024),
        ),
        # Reverse direction: drop the 1024-d vectors before the column goes back to 768.
        migrations.RunSQL(migrations.RunSQL.noop, reverse_sql=drop_vectors_not_of(768).sql),
        migrations.AlterField(
            model_name="document",
            name="format",
            field=models.CharField(
                choices=[
                    ("markdown", "Markdown"),
                    ("html", "Html"),
                    ("rst", "Rst"),
                    ("pdf", "Pdf"),
                    ("text", "Text"),
                    ("akn", "Akoma Ntoso"),
                ],
                max_length=16,
            ),
        ),
    ]
