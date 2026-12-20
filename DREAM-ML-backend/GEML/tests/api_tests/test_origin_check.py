"""Origin check on the API (#137).

A request that browsers send from another site carries an ``Origin`` header that is not
one of CORS_ALLOWED_ORIGINS. The check answers 403 before the view runs. Requests without
``Origin`` (command line, tests) are accepted.
"""

import pytest
from django.conf import settings
from django.http import JsonResponse

from GEML.origin_check import OriginCheckMiddleware

FRONTEND = "http://localhost:5173"
FOREIGN = "http://evil.example"
REFUSAL = {"status": "Origen no permitido."}

# One state-changing route per app, and the summary that writes a file on GET.
POST_URLS = ["/api/init-dvc/", "/api/ts/train-model/", "/api/create-experiment/"]


@pytest.fixture
def origins(settings):
    settings.CORS_ALLOWED_ORIGINS = [FRONTEND, "http://127.0.0.1:5173"]
    return settings.CORS_ALLOWED_ORIGINS


def reaches_the_view(response):
    return response.status_code != 403 or response.json() != REFUSAL


@pytest.mark.unit
def test_the_middleware_is_enabled_right_after_cors():
    middleware = settings.MIDDLEWARE
    position = middleware.index("corsheaders.middleware.CorsMiddleware")

    assert middleware[position + 1] == "GEML.origin_check.OriginCheckMiddleware"


@pytest.mark.django_db
@pytest.mark.integration
@pytest.mark.parametrize("url", POST_URLS)
@pytest.mark.parametrize("origin", [FOREIGN, "null", "http://localhost:5174", "https://localhost:5173"])
def test_a_post_from_another_origin_is_refused_before_the_view(client, origins, url, origin):
    response = client.post(url, {}, HTTP_ORIGIN=origin)

    assert response.status_code == 403
    assert response.json() == REFUSAL


@pytest.mark.django_db
@pytest.mark.integration
@pytest.mark.parametrize("url", POST_URLS)
@pytest.mark.parametrize("origin", [FRONTEND, "http://127.0.0.1:5173"])
def test_a_post_from_the_frontend_reaches_the_view(client, origins, url, origin):
    assert reaches_the_view(client.post(url, {}, HTTP_ORIGIN=origin))


@pytest.mark.django_db
@pytest.mark.integration
@pytest.mark.parametrize("url", POST_URLS)
def test_a_post_without_origin_reaches_the_view(client, origins, url):
    assert reaches_the_view(client.post(url, {}))


@pytest.mark.django_db
@pytest.mark.integration
def test_the_allowed_origins_come_from_the_cors_setting(client, settings):
    settings.CORS_ALLOWED_ORIGINS = ["https://dream.example"]

    assert reaches_the_view(client.post("/api/init-dvc/", {}, HTTP_ORIGIN="https://dream.example"))
    assert client.post("/api/init-dvc/", {}, HTTP_ORIGIN=FRONTEND).status_code == 403


@pytest.mark.django_db
@pytest.mark.integration
@pytest.mark.parametrize("method", ["put", "patch", "delete"])
def test_other_state_changing_methods_are_checked_too(client, origins, method):
    response = getattr(client, method)("/api/init-dvc/", HTTP_ORIGIN=FOREIGN)

    assert response.status_code == 403
    assert response.json() == REFUSAL


@pytest.mark.django_db
@pytest.mark.integration
@pytest.mark.parametrize("url", ["/api/get-experiment-summary/", "/api/get-experiment-summary"])
def test_the_summary_that_writes_a_file_is_checked_on_get(client, origins, url):
    refused = client.get(url, HTTP_ORIGIN=FOREIGN)

    assert refused.status_code == 403
    assert refused.json() == REFUSAL
    assert reaches_the_view(client.get(url, HTTP_ORIGIN=FRONTEND))
    assert reaches_the_view(client.get(url))


@pytest.mark.django_db
@pytest.mark.integration
def test_other_get_requests_are_not_checked(client, origins):
    assert reaches_the_view(client.get("/api/init-dvc/", HTTP_ORIGIN=FOREIGN))


@pytest.mark.django_db
@pytest.mark.integration
def test_a_preflight_is_left_to_the_cors_middleware(client, origins):
    response = client.options(
        "/api/init-dvc/",
        HTTP_ORIGIN=FRONTEND,
        HTTP_ACCESS_CONTROL_REQUEST_METHOD="POST",
    )

    assert reaches_the_view(response)
    assert response["Access-Control-Allow-Origin"] == FRONTEND


@pytest.mark.django_db
@pytest.mark.integration
def test_the_admin_is_not_checked(client, origins):
    assert reaches_the_view(client.post("/admin/login/", {}, HTTP_ORIGIN="http://localhost:8000"))


@pytest.mark.unit
def test_a_refused_request_never_calls_the_next_handler(rf, origins):
    called = []
    middleware = OriginCheckMiddleware(lambda request: called.append(request) or JsonResponse({}))

    response = middleware(rf.post("/api/init-dvc/", HTTP_ORIGIN=FOREIGN))

    assert response.status_code == 403
    assert called == []
