"""Contract tests for train-model, start-jupyter and run-pipeline (#126, part 2).

They pin the HTTP status and the JSON keys and types the frontend cards depend on,
and what each view passes to its workflow logic. Requests go through the real URLs.
The heavy `*_logic` functions are replaced, so the view contract is what is checked.
train-model and start-jupyter read a real MLflow experiment and run from a temporary
SQLite store.

The JSON of a successful run-pipeline depends on the steps that really run, so it is
pinned by the replay tests, not here: this file only checks that the view returns the
logic result unchanged.

Odd current behavior is pinned as it is: start-jupyter answers 500, not 400, for an
unknown run (the 400 branch catches `RestException`, which a local store never
raises); run-pipeline answers 500 to malformed JSON; train-model answers 404 for an
invalid folder. Not pinned on purpose: folders outside EXPERIMENTS_DIR (changed in
Phase 1).
"""
import json
import subprocess

import mlflow
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from mlflow.tracking import MlflowClient

from api import views

from .test_contracts_setup_read import assert_shape, post, raising

pytestmark = [pytest.mark.integration, pytest.mark.django_db]

TRAIN_ERROR = {"status": str, "message": str, "error_details": str}
JUPYTER_ERROR = {"success": bool, "error": str}


def csv_file():
    return SimpleUploadedFile("data.csv", b"a,b\n1,2\n", content_type="text/csv")


def recording(result):
    """A stand-in for a `*_logic` function that keeps what it was called with."""
    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    fake.calls = calls
    return fake


@pytest.fixture
def exp_dir(tmp_path, settings):
    base = tmp_path / "experimentos"
    folder = base / "Exp_1"
    folder.mkdir(parents=True)
    settings.EXPERIMENTS_DIR = str(base)
    return folder


@pytest.fixture
def run_id(isolated_mlflow):
    with mlflow.start_run() as run:
        return run.info.run_id


@pytest.fixture
def registered_experiment(exp_dir, isolated_mlflow):
    """The MLflow experiment that create-experiment would have made, in the store the view uses."""
    uri = f"sqlite:///{(exp_dir.parent / 'shared_mlflow.db').as_posix()}"
    return MlflowClient(tracking_uri=uri).create_experiment(exp_dir.name)


# train-model


def train_form(exp_dir, **data):
    payload = {"experiment_dir": str(exp_dir), "algorithm": "logistic_regression", **data}
    return {"file": csv_file(), "data": json.dumps(payload)}


def test_train_model_answers_200_with_the_run_and_the_mlflow_link(
    client, exp_dir, registered_experiment, monkeypatch
):
    monkeypatch.setenv("MLFLOW_UI_URL", "http://mlflow.test")
    result = {
        "run_id": "r1", "val_metrics": {"accuracy": 0.9}, "test_metrics": {},
        "model_path": "models/m.pkl", "step_config": {},
    }
    logic = recording(result)
    monkeypatch.setattr(views, "train_model_logic", logic)

    response = client.post("/api/train-model/", train_form(exp_dir))

    payload = assert_shape(
        response, 200,
        {"status": str, "run_id": str, "metrics": dict, "model_path": str, "mlflow_ui": str},
    )
    assert payload == {
        "status": "success", "run_id": "r1", "metrics": {"accuracy": 0.9},
        "model_path": "models/m.pkl",
        "mlflow_ui": f"http://mlflow.test/#/experiments/{registered_experiment}/runs/r1",
    }
    kwargs = logic.calls[0][1]
    assert kwargs["dataset_file"].name == "data.csv"
    assert kwargs["data"] == json.loads(train_form(exp_dir)["data"])


def test_train_model_answers_405_to_get(client):
    response = client.get("/api/train-model/")

    assert response.status_code == 405
    assert response.json() == {
        "status": "error",
        "message": "Método no permitido. Use POST",
        "error_code": "HTTP_405_METHOD_NOT_ALLOWED",
    }


@pytest.mark.parametrize("drop", ["file", "data"])
def test_train_model_answers_400_when_the_file_or_the_data_is_missing(
    client, exp_dir, isolated_mlflow, drop
):
    form = train_form(exp_dir)
    del form[drop]

    assert_shape(client.post("/api/train-model/", form), 400, TRAIN_ERROR)


def test_train_model_answers_400_for_invalid_json_in_data(client, isolated_mlflow):
    response = client.post("/api/train-model/", {"file": csv_file(), "data": "{not json"})

    assert_shape(response, 400, TRAIN_ERROR)


def test_train_model_answers_404_for_an_invalid_folder(client, exp_dir, isolated_mlflow):
    form = train_form(exp_dir / "missing")

    assert_shape(client.post("/api/train-model/", form), 404, TRAIN_ERROR)


def test_train_model_answers_400_when_the_experiment_is_not_in_mlflow(
    client, exp_dir, isolated_mlflow, monkeypatch
):
    monkeypatch.setattr(views, "train_model_logic", recording({"run_id": "r1"}))

    assert_shape(client.post("/api/train-model/", train_form(exp_dir)), 400, TRAIN_ERROR)


@pytest.mark.parametrize(
    "error, status",
    [
        (ValueError("bad"), 400),
        (FileNotFoundError("missing"), 404),
        (RuntimeError("boom"), 500),
        (KeyError("other"), 500),
    ],
)
def test_train_model_error_shapes(client, exp_dir, isolated_mlflow, monkeypatch, error, status):
    monkeypatch.setattr(views, "train_model_logic", raising(error))

    assert_shape(client.post("/api/train-model/", train_form(exp_dir)), status, TRAIN_ERROR)


# start-jupyter


def jupyter(client, exp_dir, run_id, **body):
    return post(client, "start-jupyter", {"experiment_dir": str(exp_dir), "run_id": run_id, **body})


JUPYTER_RESULT = {"success": True, "notebook_url": "http://localhost:8888/n", "notebook_path": "EDA_manual.ipynb"}


@pytest.mark.parametrize("body, port", [({}, 8888), ({"port": 9999}, 9999)])
def test_start_jupyter_passes_the_logic_result_and_the_port(
    client, exp_dir, run_id, monkeypatch, body, port
):
    logic = recording(JUPYTER_RESULT)
    monkeypatch.setattr(views, "start_jupyter_logic", logic)

    response = jupyter(client, exp_dir, run_id, **body)

    assert response.status_code == 200
    assert response.json() == JUPYTER_RESULT
    assert logic.calls[0][1] == {"experiment_dir": str(exp_dir), "run_id": run_id, "port": port}


def test_start_jupyter_answers_405_to_get(client):
    response = client.get("/api/start-jupyter/")

    assert response.status_code == 405
    assert response.json() == {"success": False, "error": "Método no permitido."}


def test_start_jupyter_answers_400_for_invalid_json(client):
    assert_shape(post(client, "start-jupyter", "{not json"), 400, JUPYTER_ERROR)


@pytest.mark.parametrize("missing", ["experiment_dir", "run_id"])
def test_start_jupyter_answers_400_when_a_parameter_is_missing(client, exp_dir, run_id, missing):
    body = {"experiment_dir": str(exp_dir), "run_id": run_id, "port": 8888}
    del body[missing]

    assert_shape(post(client, "start-jupyter", body), 400, JUPYTER_ERROR)


def test_start_jupyter_answers_500_for_an_unknown_run(client, exp_dir, isolated_mlflow):
    # The view maps a missing run to 400 through RestException; a local store raises MlflowException.
    assert_shape(jupyter(client, exp_dir, "no-such-run"), 500, JUPYTER_ERROR)


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("missing"),
        PermissionError("denied"),
        subprocess.CalledProcessError(1, "git"),
        RuntimeError("boom"),
        KeyError("other"),
    ],
    ids=["not-found", "os-error", "git-or-dvc", "runtime", "unexpected"],
)
def test_start_jupyter_answers_500_when_the_logic_fails(client, exp_dir, run_id, monkeypatch, error):
    monkeypatch.setattr(views, "start_jupyter_logic", raising(error))

    payload = assert_shape(jupyter(client, exp_dir, run_id), 500, JUPYTER_ERROR)

    assert payload["success"] is False


# run-pipeline

PIPELINE_RESULT = {"status": "Pipeline ejecutado correctamente.", "experiment_dir": "new", "data_cleaning": {}}


def test_run_pipeline_passes_the_logic_result_and_the_parsed_body(client, monkeypatch):
    logic = recording(PIPELINE_RESULT)
    monkeypatch.setattr(views, "run_pipeline_logic", logic)
    body = {"directory_path": "/base", "pipeline_config": {"steps": []}}

    response = post(client, "run-pipeline", body)

    assert response.status_code == 200
    assert response.json() == PIPELINE_RESULT
    assert logic.calls[0][0] == (body,)


def test_run_pipeline_answers_405_to_get(client):
    response = client.get("/api/run-pipeline/")

    assert response.status_code == 405
    assert response.json() == {"success": False, "error": "Método no permitido."}


def test_run_pipeline_answers_500_to_malformed_json(client):
    assert_shape(post(client, "run-pipeline", "{not json"), 500, JUPYTER_ERROR)


@pytest.mark.parametrize("error", [ValueError("boom"), RuntimeError("boom")])
def test_run_pipeline_answers_500_with_the_error_text(client, monkeypatch, error):
    monkeypatch.setattr(views, "run_pipeline_logic", raising(error))

    payload = assert_shape(post(client, "run-pipeline", {}), 500, JUPYTER_ERROR)

    assert payload == {"success": False, "error": "boom"}
