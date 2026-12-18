"""Contract tests for the api setup and read endpoints (#125).

They pin the HTTP status and the JSON keys and types that the frontend cards depend
on, including odd current behavior (a JSON body that is not an object ends in 500).
Requests go through the real URLs. Folders are real and temporary; only external
commands (`dvc`, `git`, the MLflow server process, the PDF writer) are replaced.

Not pinned on purpose: how create-experiment, configure-dvc-remote, start-mlflow and
get-experiment-summary treat folders outside EXPERIMENTS_DIR. The Phase 1 path
hardening changes that, by decision of the professor.
"""
import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from api import services, utils, views

pytestmark = [pytest.mark.integration, pytest.mark.django_db]

ALLOWED_POST = {"status": "Método no permitido", "allowed_methods": ["POST"]}


def check_shape(payload, shape):
    assert set(payload) == set(shape)
    for key, kind in shape.items():
        assert isinstance(payload[key], kind), key


def assert_shape(response, status, shape):
    assert response.status_code == status
    payload = response.json()
    check_shape(payload, shape)
    return payload


def post(client, path, body=""):
    data = body if isinstance(body, str) else json.dumps(body)
    return client.post(f"/api/{path}/", data=data, content_type="application/json")


def get(client, path, **params):
    return client.get(f"/api/{path}/", params)


def raising(error):
    def fail(*args, **kwargs):
        raise error

    return fail


def run_ok(cmd, *args, **kwargs):
    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


@pytest.fixture
def base_dir(tmp_path, settings, monkeypatch):
    base = tmp_path / "experimentos"
    base.mkdir()
    settings.EXPERIMENTS_DIR = str(base)
    monkeypatch.setenv("EXPERIMENTS_DIR", str(base))
    return base


@pytest.fixture
def exp_dir(base_dir):
    folder = base_dir / "Exp_1"
    folder.mkdir()
    return folder


@pytest.mark.parametrize(
    "path, expected",
    [
        ("create-experiment", ALLOWED_POST),
        ("init-dvc", ALLOWED_POST),
        ("configure-dvc-remote", ALLOWED_POST),
        ("start-mlflow", {"status": "Método no permitido. Use POST."}),
    ],
)
def test_post_endpoints_answer_405_to_get(client, path, expected):
    response = get(client, path)

    assert response.status_code == 405
    assert response.json() == expected


@pytest.mark.parametrize("path", ["init-dvc", "configure-dvc-remote", "start-mlflow"])
def test_invalid_json_answers_400(client, base_dir, path):
    assert_shape(post(client, path, "{not json"), 400, {"status": str})


@pytest.mark.parametrize("path", ["init-dvc", "configure-dvc-remote", "start-mlflow"])
def test_missing_folder_field_answers_400(client, base_dir, path):
    assert_shape(post(client, path, {}), 400, {"status": str})


@pytest.mark.parametrize(
    "path, shape",
    [
        ("init-dvc", {"status": str, "error_type": str}),
        ("configure-dvc-remote", {"status": str, "details": str}),
        ("start-mlflow", {"status": str}),
    ],
)
def test_json_body_that_is_not_an_object_answers_500(client, base_dir, path, shape):
    assert_shape(post(client, path, "[]"), 500, shape)


# create-experiment


def test_create_experiment_answers_201_with_the_experiment_details(
    client, base_dir, isolated_mlflow, monkeypatch
):
    monkeypatch.setattr(services, "mlflow_process", None)

    payload = assert_shape(
        post(client, "create-experiment"), 201, {"status": str, "details": dict}
    )

    details = payload["details"]
    check_shape(
        details,
        {
            "experiment_id": str,
            "experiment_dir": str,
            "artifact_uri": str,
            "mlflow_tracking_uri": str,
            "mlflow_experiment_id": str,
            "experiment_name": str,
            "server_time": str,
            "server_timezone": list,
        },
    )
    assert os.path.dirname(details["experiment_dir"]) == str(base_dir)
    with open(os.path.join(details["experiment_dir"], "pipeline_config.json")) as f:
        assert json.load(f)["steps"] == []


def test_create_experiment_answers_400_when_the_base_folder_is_missing(
    client, tmp_path, monkeypatch
):
    monkeypatch.setenv("EXPERIMENTS_DIR", str(tmp_path / "missing"))

    assert_shape(
        post(client, "create-experiment"), 400, {"status": str, "suggestions": list}
    )


@pytest.mark.parametrize(
    "error, status, shape",
    [
        (ValueError("bad"), 400, {"status": str, "type": str}),
        (OSError("disk"), 500, {"status": str, "type": str, "suggestion": str}),
        (RuntimeError("boom"), 500, {"status": str, "details": str, "type": str}),
    ],
)
def test_create_experiment_error_shapes(
    client, base_dir, monkeypatch, error, status, shape
):
    monkeypatch.setattr(views, "create_experiment_logic", raising(error))

    assert_shape(post(client, "create-experiment"), status, shape)


# init-dvc


def test_init_dvc_answers_200(client, exp_dir, monkeypatch):
    monkeypatch.setattr(utils.subprocess, "run", run_ok)

    payload = assert_shape(
        post(client, "init-dvc", {"experiment_dir": str(exp_dir)}),
        200,
        {"status": str, "experiment_dir": str},
    )

    assert payload["experiment_dir"] == os.path.realpath(exp_dir)
    assert (exp_dir / ".gitignore").is_file()
    assert (exp_dir / ".dvc_cache").is_dir()


def test_init_dvc_answers_400_outside_the_base(client, base_dir):
    outside = str(base_dir.parent)

    payload = assert_shape(
        post(client, "init-dvc", {"experiment_dir": outside}),
        400,
        {"status": str, "directory": str},
    )

    assert payload["directory"] == outside


def test_init_dvc_answers_500_when_a_command_fails(client, exp_dir, monkeypatch):
    error = subprocess.CalledProcessError(1, ["git", "init"], stderr=b"boom")
    monkeypatch.setattr(utils.subprocess, "run", raising(error))

    payload = assert_shape(
        post(client, "init-dvc", {"experiment_dir": str(exp_dir)}),
        500,
        {"status": str, "error_details": str},
    )

    assert payload["error_details"] == "boom"


# configure-dvc-remote


def test_configure_dvc_remote_answers_200(client, exp_dir, base_dir, monkeypatch):
    monkeypatch.setattr(utils.subprocess, "run", run_ok)

    payload = assert_shape(
        post(client, "configure-dvc-remote", {"experiment_dir": str(exp_dir)}),
        200,
        {"status": str, "remote_path": str},
    )

    assert payload["remote_path"] == str(base_dir / "dvc_remote")
    assert (base_dir / "dvc_remote").is_dir()


def test_configure_dvc_remote_answers_400_for_a_missing_folder(client, base_dir):
    body = {"experiment_dir": str(base_dir / "missing")}

    assert_shape(
        post(client, "configure-dvc-remote", body), 400, {"status": str, "details": str}
    )


@pytest.mark.parametrize(
    "error, shape",
    [
        (
            subprocess.CalledProcessError(1, ["dvc", "remote", "list"], stderr="bad"),
            {"status": str, "details": str, "command": list},
        ),
        (PermissionError("denied"), {"status": str, "details": str}),
    ],
)
def test_configure_dvc_remote_answers_500_when_the_system_fails(
    client, exp_dir, monkeypatch, error, shape
):
    monkeypatch.setattr(utils.subprocess, "run", raising(error))

    assert_shape(
        post(client, "configure-dvc-remote", {"experiment_dir": str(exp_dir)}), 500, shape
    )


# start-mlflow


def test_start_mlflow_answers_200(client, base_dir, monkeypatch):
    monkeypatch.setattr(utils, "mlflow_process", None)
    monkeypatch.setattr(
        utils.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=4321, poll=lambda: None)
    )
    monkeypatch.setattr(utils, "is_mlflow_running", lambda url, timeout=5: True)

    payload = assert_shape(
        post(client, "start-mlflow", {"directory_path": str(base_dir)}),
        200,
        {
            "status": str,
            "backend_store_uri": str,
            "artifact_store": str,
            "log_stdout": str,
            "log_stderr": str,
        },
    )

    assert payload["backend_store_uri"].startswith("sqlite:///")
    assert os.path.isdir(payload["artifact_store"])
    assert os.path.isfile(payload["log_stdout"])


def test_start_mlflow_answers_400_for_a_missing_folder(client, base_dir):
    body = {"directory_path": str(base_dir / "missing")}

    assert_shape(post(client, "start-mlflow", body), 400, {"status": str})


@pytest.mark.parametrize("error, status", [(ValueError("bad"), 400), (RuntimeError("boom"), 500)])
def test_start_mlflow_error_shapes(client, base_dir, monkeypatch, error, status):
    monkeypatch.setattr(views, "start_mlflow_logic", raising(error))

    assert_shape(
        post(client, "start-mlflow", {"directory_path": str(base_dir)}),
        status,
        {"status": str},
    )


# get-pipeline-config


def test_get_pipeline_config_answers_200_with_the_file_content(client, exp_dir):
    config = {"experiment_id": "e1", "steps": [{"step": "data_cleaning"}]}
    (exp_dir / "pipeline_config.json").write_text(json.dumps(config))

    response = get(client, "get-pipeline-config", directory_path=str(exp_dir))

    assert response.status_code == 200
    assert response.json() == config


def test_get_pipeline_config_only_allows_safe_methods(client, exp_dir):
    response = client.post("/api/get-pipeline-config/")

    assert response.status_code == 405
    assert set(response["Allow"].split(", ")) == {"GET", "HEAD"}


def test_get_pipeline_config_answers_400_without_a_valid_folder(client, base_dir):
    assert_shape(get(client, "get-pipeline-config"), 400, {"status": str})
    assert_shape(
        get(client, "get-pipeline-config", directory_path=str(base_dir.parent)),
        400,
        {"status": str},
    )


def test_get_pipeline_config_answers_404_without_a_config(client, exp_dir):
    response = get(client, "get-pipeline-config", directory_path=str(exp_dir))

    assert_shape(response, 404, {"status": str})


def test_get_pipeline_config_answers_500_for_a_broken_file(client, exp_dir):
    (exp_dir / "pipeline_config.json").write_text("{broken")

    response = get(client, "get-pipeline-config", directory_path=str(exp_dir))

    assert_shape(response, 500, {"status": str})


# get-experiment-summary


def write_fake_pdf(config_path, output_path):
    with open(output_path, "wb") as f:
        f.write(b"%PDF-fake")


def test_get_experiment_summary_answers_200_with_a_pdf(client, exp_dir, monkeypatch):
    (exp_dir / "pipeline_config.json").write_text("{}")
    monkeypatch.setattr(views, "generate_experiment_summary_pdf", write_fake_pdf)

    response = get(client, "get-experiment-summary", directory_path=str(exp_dir))

    assert response.status_code == 200
    assert response["Content-Type"] == "application/pdf"
    assert response["Content-Disposition"] == 'attachment; filename="experiment_summary.pdf"'
    assert response.content == b"%PDF-fake"


def test_get_experiment_summary_only_allows_safe_methods(client):
    assert client.post("/api/get-experiment-summary/").status_code == 405


def test_get_experiment_summary_answers_400_without_a_valid_folder(client, base_dir):
    assert_shape(get(client, "get-experiment-summary"), 400, {"status": str})
    missing = str(base_dir / "missing")
    assert_shape(
        get(client, "get-experiment-summary", directory_path=missing), 400, {"status": str}
    )


def test_get_experiment_summary_answers_404_without_a_config(client, exp_dir):
    response = get(client, "get-experiment-summary", directory_path=str(exp_dir))

    assert_shape(response, 404, {"status": str})


@pytest.mark.parametrize(
    "generator, status",
    [
        (raising(KeyError("experiment_id")), 400),
        (raising(FileNotFoundError("config")), 400),
        (raising(ValueError("json")), 400),
        (raising(RuntimeError("boom")), 500),
        (lambda config_path, output_path: None, 500),
    ],
)
def test_get_experiment_summary_error_shapes(client, exp_dir, monkeypatch, generator, status):
    (exp_dir / "pipeline_config.json").write_text("{}")
    monkeypatch.setattr(views, "generate_experiment_summary_pdf", generator)

    response = get(client, "get-experiment-summary", directory_path=str(exp_dir))

    assert_shape(response, status, {"status": str})
