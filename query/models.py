from django.contrib.postgres.fields import ArrayField
from django.db import models


class QueryLog(models.Model):
    request_id = models.CharField(max_length=64, unique=True)
    # Legacy logs identify callers only by the first 12 characters of the key hash.
    key_id = models.CharField(max_length=12, blank=True, db_index=True)
    # Full identity for new rows: budgeting and feedback must not share 48-bit prefix collisions.
    key_hash = models.CharField(max_length=64, blank=True, db_index=True, db_default="")
    collection_slugs = ArrayField(models.CharField(max_length=100), default=list, blank=True)
    question = models.TextField()
    # What retrieval searched: the question, or its standalone rewrite for a follow-up.
    search_query = models.TextField(blank=True, default="", db_default="")
    answer = models.TextField()
    found = models.BooleanField()
    grounded = models.BooleanField()
    grounding_policy = models.CharField(max_length=8, default="warn", db_default="warn")
    policy_refused = models.BooleanField(default=False, db_default=False)
    generation_attempts = models.PositiveSmallIntegerField(default=0, db_default=0)
    truncated = models.BooleanField()  # the model hit max_tokens
    # The answer never finished: the client disconnected mid-stream or the provider failed.
    aborted = models.BooleanField(default=False, db_default=False)  # db_default: old code inserts
    cited_chunk_ids = ArrayField(models.BigIntegerField(), default=list, blank=True)
    top_score = models.FloatField(null=True)
    input_tokens = models.IntegerField()
    output_tokens = models.IntegerField()
    model = models.CharField(max_length=100, blank=True)
    # Per-call attribution preserves the real primary/fallback mix behind the aggregate fields.
    model_usage = models.JSONField(default=list, db_default=[])
    latency_ms = models.FloatField()
    timings_ms = models.JSONField(default=dict)
    feedback = models.SmallIntegerField(null=True)  # 1 or -1
    feedback_comment = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        indexes = [models.Index(fields=["key_id", "created_at"], name="querylog_key_day_idx")]

    def __str__(self) -> str:
        return self.request_id
