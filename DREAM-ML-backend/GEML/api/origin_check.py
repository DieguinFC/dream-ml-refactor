"""Refuse cross-site requests to the API (#137).

The API views are exempt from Django's CSRF check because the frontend is a single-page
app on another origin that sends no CSRF token. Browsers always send the ``Origin``
header on a cross-origin ``POST``, so a request whose ``Origin`` is not one of the
allowed frontend origins is refused. A request without ``Origin`` (command line, tests)
is accepted, as it cannot come from a page in the user's browser.
"""

from django.conf import settings
from django.http import JsonResponse

API_PREFIX = "/api/"
SAFE_METHODS = ("GET", "HEAD", "OPTIONS", "TRACE")
# A GET that writes a file, so it gets the same check as a POST.
CHECKED_GET_PATH = "/api/get-experiment-summary"


class OriginCheckMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if self._refused(request):
            return JsonResponse({"status": "Origen no permitido."}, status=403)
        return self.get_response(request)

    @staticmethod
    def _refused(request) -> bool:
        if not request.path.startswith(API_PREFIX):
            return False
        origin = request.headers.get("Origin")
        if origin is None:
            return False
        if request.method in SAFE_METHODS and request.path.rstrip("/") != CHECKED_GET_PATH:
            return False
        return origin not in settings.CORS_ALLOWED_ORIGINS
