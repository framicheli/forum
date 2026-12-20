import os

from django.conf import settings
from django.core.wsgi import get_wsgi_application

from config.security import check_anonymous_access, check_secret_key

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

application = get_wsgi_application()
check_secret_key(debug=settings.DEBUG, secret_key=settings.SECRET_KEY)
check_anonymous_access(
    debug=settings.DEBUG,
    require_api_key=settings.RAG_REQUIRE_API_KEY,
    allow_anonymous=settings.RAG_ALLOW_ANONYMOUS,
)
