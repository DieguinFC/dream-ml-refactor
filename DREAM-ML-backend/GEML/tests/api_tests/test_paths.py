"""Tests for experiment path validation and its use in init-dvc (#130) and
get-pipeline-config (#145)."""

import json
import os
import subprocess
from unittest.mock import patch

import pytest
from django.test import RequestFactory

from api import views
from api.paths import (
    ExperimentNotFoundError,
    ExperimentPathError,
    resolve_experiment_dir,
    try_resolve_experiment_dir,
)


@pytest.fixture
def base_dir(tmp_path, settings):
    base = tmp_path / "experimentos"
    base.mkdir()
    settings.EXPERIMENTS_DIR = str(base)
    return base


@pytest.fixture
def exp_dir(base_dir):
    folder = base_dir / "Exp_1"
    folder.mkdir()
    return folder


def post_init_dvc(experiment_dir):
    request = RequestFactory().post(
        "/api/init-dvc/",
        data=json.dumps({"experiment_dir": experiment_dir}),
        content_type="application/json",
    )
    response = views.init_dvc(request)
    return response.status_code, json.loads(response.content)


def get_pipeline_config(params):
    request = RequestFactory().get("/api/get-pipeline-config/", params)
    response = views.get_pipeline_config(request)
    return response.status_code, json.loads(response.content)


@pytest.mark.unit
class TestResolveExperimentDir:
    def test_accepts_a_folder_inside_the_base(self, exp_dir):
        assert resolve_experiment_dir(str(exp_dir)) == os.path.realpath(exp_dir)

    def test_rejects_a_missing_folder_inside_the_base(self, base_dir):
        with pytest.raises(ExperimentPathError, match="no existe"):
            resolve_experiment_dir(str(base_dir / "missing"))

    def test_a_missing_folder_is_told_apart_from_one_outside_the_base(self, base_dir):
        with pytest.raises(ExperimentNotFoundError):
            resolve_experiment_dir(str(base_dir / "missing"))
        with pytest.raises(ExperimentPathError) as outside:
            resolve_experiment_dir(str(base_dir.parent))
        assert not isinstance(outside.value, ExperimentNotFoundError)

    def test_try_resolve_tells_the_refusals_apart_without_raising(self, base_dir, exp_dir):
        assert try_resolve_experiment_dir(str(exp_dir)) == (os.path.realpath(exp_dir), None)
        assert try_resolve_experiment_dir(str(base_dir / "missing")) == (None, "missing")
        assert try_resolve_experiment_dir(str(base_dir.parent)) == (None, "refused")
        assert try_resolve_experiment_dir(None) == (None, "refused")
        assert try_resolve_experiment_dir(str(base_dir), allow_base=True) == (os.path.realpath(base_dir), None)

    def test_rejects_a_file_inside_the_base(self, base_dir):
        file_path = base_dir / "data.csv"
        file_path.write_text("a,b\n")

        with pytest.raises(ExperimentPathError, match="no existe"):
            resolve_experiment_dir(str(file_path))

    def test_accepts_the_base_only_when_asked(self, base_dir):
        assert resolve_experiment_dir(str(base_dir), allow_base=True) == os.path.realpath(base_dir)
        with pytest.raises(ExperimentPathError):
            resolve_experiment_dir(str(base_dir))

    @pytest.mark.parametrize(
        "relative",
        [
            "..",
            "experimentos/..",
            "experimentos/Exp_1/../../outside",
            "outside",
            "experimentos-2/Exp_1",
        ],
    )
    def test_rejects_paths_outside_the_base(self, base_dir, relative):
        with pytest.raises(ExperimentPathError):
            resolve_experiment_dir(os.path.join(str(base_dir.parent), relative))

    @pytest.mark.parametrize("value", ["", None, 5, ["a"], "a\0b"])
    def test_rejects_empty_and_invalid_values(self, base_dir, value):
        with pytest.raises(ExperimentPathError):
            resolve_experiment_dir(value)

    def test_rejects_a_symlink_that_points_outside(self, base_dir):
        outside = base_dir.parent / "outside"
        outside.mkdir()
        link = base_dir / "link"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError:
            pytest.skip("creating symlinks needs extra privileges on Windows, see #130")

        with pytest.raises(ExperimentPathError):
            resolve_experiment_dir(str(link))


@pytest.mark.unit
class TestInitDvcCurrentContract:
    """Behavior that existed before path validation and must not change."""

    def test_missing_folder_inside_the_base_answers_400(self, base_dir):
        path = str(base_dir / "missing")

        status, body = post_init_dvc(path)

        assert status == 400
        assert set(body) == {"status", "directory"}
        assert body["status"].startswith("Error de validación: ")

    @pytest.mark.parametrize(
        "error, keys",
        [
            (subprocess.CalledProcessError(1, "dvc init"), {"status", "error_details"}),
            (PermissionError("denied"), {"status", "directory"}),
            (RuntimeError("boom"), {"status", "error_type"}),
        ],
    )
    def test_failures_answer_500(self, exp_dir, error, keys):
        with patch("api.views.init_dvc_logic", side_effect=error):
            status, body = post_init_dvc(str(exp_dir))

        assert status == 500
        assert set(body) == keys


@pytest.mark.unit
class TestInitDvcPathValidation:
    def test_folder_inside_the_base_reaches_the_logic(self, exp_dir):
        # Set after creation: the session-wide CodeCarbon patch in conftest.py
        # breaks the return_value keyword of patch().
        with patch("api.views.init_dvc_logic") as logic:
            logic.return_value = {"status": "ok"}
            status, _ = post_init_dvc(str(exp_dir))

        assert status == 200
        logic.assert_called_once_with(os.path.realpath(exp_dir))

    @pytest.mark.parametrize("name", ["..", "../outside", "../experimentos-2"])
    def test_outside_path_answers_400_and_runs_nothing(self, base_dir, name):
        requested = os.path.join(str(base_dir), name)

        with patch("api.views.init_dvc_logic") as logic:
            status, body = post_init_dvc(requested)

        assert status == 400
        assert body["directory"] == requested
        assert body["status"].startswith("Error de validación: ")
        logic.assert_not_called()


@pytest.mark.unit
class TestGetPipelineConfigPathValidation:
    @pytest.mark.parametrize(
        "params",
        [
            {"directory_path": "/"},
            {"directory_path": "../outside"},
            {},
        ],
    )
    def test_invalid_path_answers_400(self, base_dir, params):
        status, body = get_pipeline_config(params)

        assert status == 400
        assert set(body) == {"status"}

    def test_outside_folder_is_never_read(self, base_dir):
        outside = base_dir.parent / "outside"
        outside.mkdir()
        (outside / "pipeline_config.json").write_text('{"steps": []}', encoding="utf-8")

        status, body = get_pipeline_config({"directory_path": str(outside)})

        assert status == 400
        assert body == {"status": "La ruta está fuera de EXPERIMENTS_DIR"}

    def test_missing_folder_inside_the_base_answers_400(self, base_dir):
        status, body = get_pipeline_config({"directory_path": str(base_dir / "missing")})

        assert status == 400
        assert body == {"status": "La carpeta del experimento no existe"}

    def test_config_inside_the_base_answers_200(self, exp_dir):
        (exp_dir / "pipeline_config.json").write_text('{"steps": [{"step": "eda"}]}', encoding="utf-8")

        status, body = get_pipeline_config({"directory_path": str(exp_dir)})

        assert status == 200
        assert body == {"steps": [{"step": "eda"}]}

    def test_folder_without_config_answers_404(self, exp_dir):
        status, body = get_pipeline_config({"directory_path": str(exp_dir)})

        assert status == 404
        assert body == {"status": "No hay configuraciones registradas aún."}

    def test_invalid_config_answers_500(self, exp_dir):
        (exp_dir / "pipeline_config.json").write_text("invalid json {{{", encoding="utf-8")

        status, body = get_pipeline_config({"directory_path": str(exp_dir)})

        assert status == 500
        assert body["status"].startswith("Error al leer las configuraciones: ")
