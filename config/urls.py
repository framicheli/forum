from django.urls import include, path

from . import health, metrics

urlpatterns = [
    path("healthz", health.healthz),
    path("readyz", health.readyz),
    path("metrics", metrics.metrics),
    path("api/", include("documents.urls")),
    path("api/", include("query.urls")),
]
