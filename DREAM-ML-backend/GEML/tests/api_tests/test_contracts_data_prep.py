"""Contract tests for the api data preparation endpoints (#126, part 1).

analyze-csv, upload-and-clean-csv, generate-eda and encode-csv. They pin the HTTP
status and the JSON keys and types the frontend cards depend on, and how each view
parses its request before it calls the workflow logic. Requests go through the real
URLs. analyze-csv runs its real logic; the other three replace `*_logic` (already
covered in test_services.py) and the view contract is what they check. encode-csv
reads a real MLflow run from a temporary SQLite store.

Odd current behavior is pinned as it is: a missing file answers 405, and encode-csv
answers 500, not 400, for an unknown run because `mlflow.get_run` raises.
Not pinned on purpose: folders outside EXPERIMENTS_DIR (changed in Phase 1).
"""
import subprocess

import mlflow
import pandas as pd
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile

from api import views

from .test_contracts_setup_read import assert_shape, post, raising

pytestmark = [pytest.mark.integration, pytest.mark.django_db]

OVER_10_MB = b"a\n" + b"x" * (10 * 1024 * 1024)
ERRORS = [
    (ValueError("bad"), 400),
    (FileNotFoundError("missing"), 500),
    (RuntimeError("boom"), 500),
    (KeyError("other"), 500),
]


def csv_file(content=b"a,b\n1,2\n", name="data.csv"):
    return SimpleUploadedFile(name, content, content_type="text/csv")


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


# analyze-csv


def test_analyze_csv_answers_200_with_the_columns(client):
    response = client.post("/api/analyze-csv/", {"file": csv_file()})

    assert assert_shape(response, 200, {"columns": list})["columns"] == ["a", "b"]


def test_analyze_csv_answers_405_without_a_file_or_post(client):
    for response in (client.get("/api/analyze-csv/"), client.post("/api/analyze-csv/")):
        assert response.status_code == 405
        assert response.json() == {"error": "Método no permitido"}


@pytest.mark.parametrize(
    "upload",
    [
        {"content": b"a,b\n1,2\n", "name": "data.txt"},
        {"content": OVER_10_MB, "name": "big.csv"},
        {"content": b"", "name": "empty.csv"},
    ],
    ids=["not-csv", "over-10-mb", "empty"],
)
def test_analyze_csv_answers_400_for_a_bad_file(client, upload):
    response = client.post("/api/analyze-csv/", {"file": csv_file(**upload)})

    assert_shape(response, 400, {"error": str})


@pytest.mark.parametrize(
    "error, status", [(pd.errors.ParserError("bad"), 400), (RuntimeError("boom"), 500)]
)
def test_analyze_csv_error_shapes(client, monkeypatch, error, status):
    monkeypatch.setattr(views, "analyze_csv_logic", raising(error))

    assert_shape(client.post("/api/analyze-csv/", {"file": csv_file()}), status, {"error": str})


# upload-and-clean-csv


def upload(client, exp_dir, file=None, **fields):
    data = {"file": file or csv_file(), "experiment_dir": str(exp_dir), **fields}
    return client.post("/api/upload-and-clean-csv/", data)


CLEANED = {"status": "ok", "run_id": "r1", "raw_file_path": "raw/a.csv", "processed_eda_path": "p/a.csv"}


def test_upload_and_clean_passes_the_logic_result_and_parsed_options(client, exp_dir, monkeypatch):
    logic = recording(CLEANED)
    monkeypatch.setattr(views, "upload_and_clean_csv_logic", logic)

    response = upload(
        client, exp_dir, eliminar_duplicados="true", filtrar_outliers="True",
        relleno_valores_numericos="valor", valor_imputacion="2.5",
    )

    assert response.status_code == 200
    assert response.json() == CLEANED
    kwargs = logic.calls[0][1]
    assert kwargs["csv_file"].name == "data.csv"
    assert kwargs["experiment_dir"] == str(exp_dir)
    assert kwargs["eliminar_duplicados"] is True
    assert kwargs["filtrar_outliers"] is True
    assert kwargs["relleno_valores_numericos"] == "valor"
    assert kwargs["valor_imputacion"] == 2.5


def test_upload_and_clean_defaults_when_options_are_missing(client, exp_dir, monkeypatch):
    logic = recording(CLEANED)
    monkeypatch.setattr(views, "upload_and_clean_csv_logic", logic)

    upload(client, exp_dir)

    kwargs = logic.calls[0][1]
    assert (kwargs["eliminar_duplicados"], kwargs["filtrar_outliers"]) == (False, False)
    assert (kwargs["relleno_valores_numericos"], kwargs["valor_imputacion"]) == ("dejar", None)


def test_upload_and_clean_answers_405_without_a_file_or_post(client):
    for response in (client.get("/api/upload-and-clean-csv/"), client.post("/api/upload-and-clean-csv/")):
        assert response.status_code == 405
        assert response.json() == {"status": "Método no permitido"}


@pytest.mark.parametrize(
    "case",
    [
        {"experiment_dir": ""},
        {"experiment_dir": "missing"},
        {"file": csv_file(name="data.txt")},
        {"file": csv_file(OVER_10_MB, "big.csv")},
        {"relleno_valores_numericos": "valor"},
        {"relleno_valores_numericos": "valor", "valor_imputacion": "abc"},
    ],
    ids=["no-dir", "missing-dir", "not-csv", "over-10-mb", "no-value", "bad-value"],
)
def test_upload_and_clean_answers_400_for_a_bad_request(client, exp_dir, case):
    fields = dict(case)
    if fields.get("experiment_dir") == "missing":
        fields["experiment_dir"] = str(exp_dir / "missing")
    data = {"file": csv_file(), "experiment_dir": str(exp_dir), **fields}

    assert_shape(client.post("/api/upload-and-clean-csv/", data), 400, {"status": str})


@pytest.mark.parametrize(
    "error, status",
    [(subprocess.CalledProcessError(1, "dvc add"), 500)] + ERRORS,
)
def test_upload_and_clean_error_shapes(client, exp_dir, monkeypatch, error, status):
    monkeypatch.setattr(views, "upload_and_clean_csv_logic", raising(error))

    assert_shape(upload(client, exp_dir), status, {"status": str})


# generate-eda


def eda_body(exp_dir, **changes):
    return {"dataset_type": "eda", "experiment_dir": str(exp_dir), "run_id": "r1", **changes}


EDA_RESULT = {"success": True, "ydata_report_path": "y.html", "sweetviz_report_path": "s.html", "run_id": "r1"}


def test_generate_eda_passes_the_logic_result(client, exp_dir, monkeypatch):
    logic = recording(EDA_RESULT)
    monkeypatch.setattr(views, "generate_eda_logic", logic)

    response = post(client, "generate-eda", eda_body(exp_dir))

    assert response.status_code == 200
    assert response.json() == EDA_RESULT
    assert logic.calls[0][0] == ("eda", str(exp_dir), "r1")


def test_generate_eda_answers_405_to_get(client):
    response = client.get("/api/generate-eda/")

    assert response.status_code == 405
    assert response.json() == {"success": False, "error": "Método no permitido."}


@pytest.mark.parametrize(
    "changes",
    [{"dataset_type": "other"}, {"dataset_type": None}, {"experiment_dir": "missing"}, {"run_id": ""}],
    ids=["bad-type", "no-type", "missing-dir", "no-run-id"],
)
def test_generate_eda_answers_400_for_a_bad_request(client, exp_dir, changes):
    body = eda_body(exp_dir, **changes)
    if body["experiment_dir"] == "missing":
        body["experiment_dir"] = str(exp_dir / "missing")

    assert_shape(post(client, "generate-eda", body), 400, {"success": bool, "error": str})


def test_generate_eda_answers_400_for_invalid_json(client):
    assert_shape(post(client, "generate-eda", "{not json"), 400, {"success": bool, "error": str})


@pytest.mark.parametrize("error, status", ERRORS)
def test_generate_eda_error_shapes(client, exp_dir, monkeypatch, error, status):
    monkeypatch.setattr(views, "generate_eda_logic", raising(error))

    payload = assert_shape(post(client, "generate-eda", eda_body(exp_dir)), status, {"success": bool, "error": str})

    assert payload["success"] is False


# encode-csv


def encode(client, exp_dir, run_id, file=None, **fields):
    data = {
        "file": file or csv_file(), "experiment_dir": str(exp_dir), "input_features": "a, b",
        "target_variables": "c", "run_id": run_id, **fields,
    }
    return client.post("/api/encode-csv/", data)


def test_encode_csv_passes_the_logic_result_and_parsed_options(client, exp_dir, run_id, monkeypatch):
    result = {"status": "ok", "processed_train_path": "processed/t.csv", "run_id": run_id}
    logic = recording(result)
    monkeypatch.setattr(views, "encode_csv_logic", logic)

    response = encode(client, exp_dir, run_id, encode_target_ohe="true")

    assert response.status_code == 200
    assert response.json() == result
    kwargs = logic.calls[0][1]
    assert kwargs["input_features"] == ["a", "b"]
    assert kwargs["target_variables"] == ["c"]
    assert (kwargs["apply_target_ohe"], kwargs["apply_target_label"]) == (True, False)
    assert kwargs["experiment_dir"] == str(exp_dir)


def test_encode_csv_answers_405_to_get(client):
    response = client.get("/api/encode-csv/")

    assert response.status_code == 405
    assert response.json() == {"status": "Método no permitido."}


def test_encode_csv_answers_400_without_a_file(client, exp_dir):
    response = client.post("/api/encode-csv/", {"experiment_dir": str(exp_dir)})

    assert_shape(response, 400, {"status": str})


@pytest.mark.parametrize("missing", ["input_features", "target_variables"])
def test_encode_csv_answers_400_without_variables(client, exp_dir, run_id, missing):
    response = encode(client, exp_dir, run_id, **{missing: ""})

    assert_shape(response, 400, {"status": str})


def test_encode_csv_answers_500_for_an_unknown_run(client, exp_dir, isolated_mlflow):
    # The view expects get_run to return None; MLflow raises, so the generic handler answers.
    assert_shape(encode(client, exp_dir, "no-such-run"), 500, {"status": str})


@pytest.mark.parametrize(
    "error, status",
    [(subprocess.CalledProcessError(1, "dvc add"), 500)] + ERRORS,
)
def test_encode_csv_error_shapes(client, exp_dir, run_id, monkeypatch, error, status):
    monkeypatch.setattr(views, "encode_csv_logic", raising(error))

    assert_shape(encode(client, exp_dir, run_id), status, {"status": str})
