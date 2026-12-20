from django.urls import path

from .views import FeedbackView, QueryView

urlpatterns = [
    path("query/", QueryView.as_view(), name="query"),
    path("query/<str:request_id>/feedback/", FeedbackView.as_view(), name="query-feedback"),
]
