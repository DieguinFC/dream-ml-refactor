"""Tests for DEBUG, allowed hosts and CORS origins read by GEML.settings."""
import os
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest

from GEML import settings as settings_module

SETTINGS_PATH = Path(settings_module.__file__)
ENV_NAMES = ("DEBUG", "DJANGO_ALLOWED_HOSTS", "DJANGO_CORS_ALLOWED_ORIGINS")
DEFAULT_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def load_settings(**env):
    """Run settings.py with only the given variables set, ignoring the local .env file."""
    with patch.dict(os.environ), patch("dotenv.load_dotenv"):
        for name in ENV_NAMES:
            os.environ.pop(name, None)
        os.environ.update(env)
        return runpy.run_path(str(SETTINGS_PATH))


@pytest.mark.unit
class TestDebug:
    def test_off_when_not_set(self):
        assert load_settings()["DEBUG"] is False

    def test_on_with_1(self):
        assert load_settings(DEBUG="1")["DEBUG"] is True

    @pytest.mark.parametrize("value", ["0", "", "true"])
    def test_off_for_any_other_value(self, value):
        assert load_settings(DEBUG=value)["DEBUG"] is False


@pytest.mark.unit
class TestAllowedHosts:
    def test_default(self):
        assert load_settings()["ALLOWED_HOSTS"] == ["localhost", "127.0.0.1"]

    def test_override_skips_spaces_and_empty_items(self):
        hosts = load_settings(DJANGO_ALLOWED_HOSTS=" example.org , backend,")["ALLOWED_HOSTS"]

        assert hosts == ["example.org", "backend"]

    def test_empty_value_uses_default(self):
        assert load_settings(DJANGO_ALLOWED_HOSTS="")["ALLOWED_HOSTS"] == ["localhost", "127.0.0.1"]


@pytest.mark.unit
class TestCorsOrigins:
    def test_default_is_the_frontend_only(self):
        loaded = load_settings()

        assert loaded["CORS_ALLOWED_ORIGINS"] == DEFAULT_ORIGINS
        assert loaded.get("CORS_ALLOW_ALL_ORIGINS", False) is False

    def test_override(self):
        origins = load_settings(DJANGO_CORS_ALLOWED_ORIGINS="https://app.example.org")["CORS_ALLOWED_ORIGINS"]

        assert origins == ["https://app.example.org"]

    def test_empty_value_uses_default(self):
        assert load_settings(DJANGO_CORS_ALLOWED_ORIGINS="")["CORS_ALLOWED_ORIGINS"] == DEFAULT_ORIGINS


@pytest.mark.unit
class TestRequests:
    @pytest.fixture(autouse=True)
    def default_origins(self, settings):
        # The session settings may come from a local .env; use the defaults here.
        settings.CORS_ALLOWED_ORIGINS = load_settings()["CORS_ALLOWED_ORIGINS"]
        settings.CORS_ALLOW_ALL_ORIGINS = False

    def test_frontend_origin_gets_the_cors_header(self, client):
        response = client.get("/api/ts/", HTTP_ORIGIN="http://localhost:5173")

        assert response.status_code == 200
        assert response["Access-Control-Allow-Origin"] == "http://localhost:5173"

    def test_foreign_origin_gets_no_cors_header(self, client):
        response = client.get("/api/ts/", HTTP_ORIGIN="http://evil.example")

        assert response.status_code == 200
        assert "Access-Control-Allow-Origin" not in response
