"""Contract tests for the time-series endpoints that had no view test yet (#127).

upload-and-clean-csv, encode-csv and train-model already have view tests; this file adds
only what they miss. It pins the HTTP status and the JSON keys and types the TS cards
depend on, through the real `/api/ts/` URLs: preview-date-standardization, generate-eda,
run-pipeline (no trailing slash), analyze-csv (the classification view mounted under
`/api/ts/`), the lag and date options of encode-csv, what upload-and-clean-csv passes to
its service, and the MLflow link of train-model. The workflow services are replaced on
the module-level instances in `apiTimeSeries.views`; preview-date-standardization and
analyze-csv run their real logic. MLflow is a real SQLite store from `isolated_mlflow`.

Odd current behavior is pinned as it is: the preview answers 200 with the error inside
`validation_warnings` when its logic fails; encode-csv answers 500, not 400, for an
unknown run because `mlflow.get_run` raises. Not pinned on purpose: folders outside
EXPERIMENTS_DIR (changed in Phase 1).
"""
import json

import mlflow
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from mlflow.tracking import MlflowClient

from apiTimeSeries import views

pytestmark = [pytest.mark.integration, pytest.mark.django_db]

NONE = type(None)
EDA_ERROR = {"success": bool, "error": str}
ERRORS = [
    (ValueError("bad"), 400),
    (FileNotFoundError("missing"), 500),
    (RuntimeError("boom"), 500),
    (KeyError("other"), 500),
]


def assert_shape(response, status, shape):
    assert response.status_code == status
    payload = response.json()
    assert set(payload) == set(shape)
    for key, kind in shape.items():
        assert isinstance(payload[key], kind), key
    return payload


def post(client, path, body=""):
    data = body if isinstance(body, str) else json.dumps(body)
    return client.post(f"/api/ts/{path}", data=data, content_type="application/json")


def csv_file(content=b"date,value\n2024-01-01,1\n2024-01-02,2\n"):
    return SimpleUploadedFile("data.csv", content, content_type="text/csv")


def raising(error):
    def fail(*args, **kwargs):
        raise error

    return fail


def recording(result):
    """A stand-in for a service method that keeps what it was called with."""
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


# analyze-csv (the classification view, mounted under /api/ts/)


def test_analyze_csv_under_ts_answers_200_with_the_columns(client):
    response = client.post("/api/ts/analyze-csv/", {"file": csv_file()})

    assert assert_shape(response, 200, {"columns": list})["columns"] == ["date", "value"]


def test_analyze_csv_under_ts_answers_405_without_a_file(client):
    response = client.post("/api/ts/analyze-csv/")

    assert response.status_code == 405
    assert response.json() == {"error": "Método no permitido"}


# preview-date-standardization


def preview(client, **fields):
    data = {"file": csv_file(), "date_column": "date", "standardization_type": "utc", **fields}
    return client.post("/api/ts/preview-date-standardization/", data)


def test_preview_answers_200_with_the_format_and_the_samples(client):
    payload = assert_shape(
        preview(client), 200,
        {"format_detection": dict, "preview_samples": list, "validation_warnings": list},
    )

    assert set(payload["preview_samples"][0]) == {"original", "transformed"}
    assert payload["preview_samples"][0]["transformed"].endswith("+00:00")


def test_preview_answers_200_with_a_warning_for_an_unknown_column(client):
    payload = assert_shape(
        preview(client, date_column="missing"), 200,
        {"format_detection": NONE, "preview_samples": list, "validation_warnings": list},
    )

    assert payload["preview_samples"] == [] and len(payload["validation_warnings"]) == 1


def test_preview_answers_200_with_the_error_inside_the_warnings_when_the_logic_fails(client):
    response = client.post(
        "/api/ts/preview-date-standardization/",
        {"file": csv_file(b""), "date_column": "date", "standardization_type": "utc"},
    )

    payload = assert_shape(
        response, 200,
        {"format_detection": NONE, "preview_samples": list, "validation_warnings": list},
    )
    assert payload["validation_warnings"][0].startswith("Error processing preview")


def test_preview_answers_405_to_get(client):
    response = client.get("/api/ts/preview-date-standardization/")

    assert response.status_code == 405
    assert response.json() == {"error": "Method not allowed"}


def test_preview_answers_400_without_a_file(client):
    response = client.post("/api/ts/preview-date-standardization/", {"date_column": "date"})

    assert assert_shape(response, 400, {"error": str})["error"] == "No file provided"


@pytest.mark.parametrize("missing", ["date_column", "standardization_type"])
def test_preview_answers_400_without_a_parameter(client, missing):
    assert_shape(preview(client, **{missing: ""}), 400, {"error": str})


def test_preview_answers_500_when_the_service_fails(client, monkeypatch):
    monkeypatch.setattr(views.preProcessingService, "preview_date_transformation", raising(RuntimeError("boom")))

    assert_shape(preview(client), 500, {"error": str})


# generate-eda


def eda_body(exp_dir, **changes):
    return {"dataset_type": "eda", "experiment_dir": str(exp_dir), "run_id": "r1", **changes}


def test_generate_eda_passes_the_service_result(client, exp_dir, monkeypatch):
    result = {"success": True, "ydata_report_path": "y.html", "sweetviz_report_path": "s.html", "run_id": "r1"}
    logic = recording(result)
    monkeypatch.setattr(views.edaService, "generate_eda_logic", logic)

    response = post(client, "generate-eda/", eda_body(exp_dir))

    assert response.status_code == 200
    assert response.json() == result
    assert logic.calls[0][0] == ("eda", str(exp_dir), "r1")


def test_generate_eda_answers_405_to_get(client):
    response = client.get("/api/ts/generate-eda/")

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

    assert_shape(post(client, "generate-eda/", body), 400, EDA_ERROR)


def test_generate_eda_answers_400_for_invalid_json(client):
    assert_shape(post(client, "generate-eda/", "{not json"), 400, EDA_ERROR)


@pytest.mark.parametrize("error, status", ERRORS)
def test_generate_eda_error_shapes(client, exp_dir, monkeypatch, error, status):
    monkeypatch.setattr(views.edaService, "generate_eda_logic", raising(error))

    payload = assert_shape(post(client, "generate-eda/", eda_body(exp_dir)), status, EDA_ERROR)

    assert payload["success"] is False


# run-pipeline (the route has no trailing slash)


def test_run_pipeline_passes_the_service_result_and_the_parsed_body(client, monkeypatch):
    result = {"status": "Pipeline ejecutado correctamente.", "experiment_dir": "new"}
    logic = recording(result)
    monkeypatch.setattr(views.pipelineService, "run_pipeline_logic", logic)
    body = {"directory_path": "/base", "pipeline_config": {"steps": []}}

    response = post(client, "run-pipeline", body)

    assert response.status_code == 200
    assert response.json() == result
    assert logic.calls[0][0] == (body,)


def test_run_pipeline_has_no_trailing_slash(client):
    assert post(client, "run-pipeline/", {}).status_code == 404


def test_run_pipeline_answers_405_to_get(client):
    response = client.get("/api/ts/run-pipeline")

    assert response.status_code == 405
    assert response.json() == {"success": False, "error": "Método no permitido."}


def test_run_pipeline_answers_500_to_malformed_json(client):
    assert_shape(post(client, "run-pipeline", "{not json"), 500, EDA_ERROR)


@pytest.mark.parametrize("error", [ValueError("boom"), RuntimeError("boom")])
def test_run_pipeline_answers_500_with_the_error_text(client, monkeypatch, error):
    monkeypatch.setattr(views.pipelineService, "run_pipeline_logic", raising(error))

    assert post(client, "run-pipeline", {}).json() == {"success": False, "error": "boom"}


# encode-csv: the lag and date options, and the unknown run


def encode(client, exp_dir, run_id, **fields):
    data = {
        "file": csv_file(), "experiment_dir": str(exp_dir), "input_features": "a, b",
        "target_variables": "c", "run_id": run_id, **fields,
    }
    return client.post("/api/ts/encode-csv/", data)


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({}, (0, "leave_as_is", None)),
        ({"lag_periods": "3", "lag_nan_handling": "drop", "date_column": "date"}, (3, "drop", "date")),
        ({"lag_nan_handling": "forward_fill", "date_column": ""}, (0, "forward_fill", None)),
    ],
    ids=["defaults", "all-set", "empty-date-column"],
)
def test_encode_csv_passes_the_lag_and_date_options(client, exp_dir, run_id, monkeypatch, fields, expected):
    logic = recording({"status": "ok", "processed_train_path": "p.csv", "run_id": run_id})
    monkeypatch.setattr(views.dataEncodingService, "encode_csv_logic", logic)

    assert encode(client, exp_dir, run_id, **fields).status_code == 200

    kwargs = logic.calls[0][1]
    assert (kwargs["lag_periods"], kwargs["lag_nan_handling"], kwargs["date_column"]) == expected
    assert kwargs["input_features"] == ["a", "b"]


@pytest.mark.parametrize(
    "fields",
    [{"lag_periods": "-1"}, {"lag_periods": "abc"}, {"lag_nan_handling": "bad"}],
    ids=["negative-lag", "non-integer-lag", "bad-nan-handling"],
)
def test_encode_csv_answers_400_for_a_bad_lag_option(client, exp_dir, fields):
    assert_shape(encode(client, exp_dir, "r1", **fields), 400, {"status": str})


def test_encode_csv_answers_500_for_an_unknown_run(client, exp_dir, isolated_mlflow):
    # The view expects get_run to return None; MLflow raises, so the generic handler answers.
    assert_shape(encode(client, exp_dir, "no-such-run"), 500, {"status": str})


# upload-and-clean-csv: what the service receives


def test_upload_and_clean_passes_only_the_file_the_folder_and_the_optional_methods(
    client, exp_dir, monkeypatch
):
    result = {"status": "ok", "run_id": "r1", "raw_file_path": "raw/a.csv", "processed_eda_path": "p/a.csv"}
    logic = recording(result)
    monkeypatch.setattr(views.preProcessingService, "upload_and_clean_csv_logic", logic)
    methods = '[{"column": "value", "method": "mean"}]'

    response = client.post(
        "/api/ts/upload-and-clean-csv/",
        {"file": csv_file(), "experiment_dir": str(exp_dir), "eliminar_duplicados": "true",
         "optional_methods": methods},
    )

    assert response.status_code == 200
    assert response.json() == result
    kwargs = logic.calls[0][1]
    # The cleaning flags are parsed and checked by the view but not forwarded.
    assert set(kwargs) == {"csv_file", "experiment_dir", "optional_methods"}
    assert kwargs["optional_methods"] == methods


# train-model: the MLflow link with a real experiment


def test_train_model_link_carries_the_real_experiment_id(client, exp_dir, isolated_mlflow, monkeypatch):
    uri = f"sqlite:///{(exp_dir.parent / 'shared_mlflow.db').as_posix()}"
    experiment_id = MlflowClient(tracking_uri=uri).create_experiment(exp_dir.name)
    monkeypatch.setenv("MLFLOW_UI_URL", "http://mlflow.test")
    result = {"run_id": "r1", "val_metrics": {"rmse": 1.5}, "model_path": "models/m.pkl"}
    monkeypatch.setattr(views.trainModelService, "train_model_logic", recording(result))
    form = {"file": csv_file(), "data": json.dumps({"experiment_dir": str(exp_dir), "algorithm": "arima"})}

    payload = assert_shape(
        client.post("/api/ts/train-model/", form), 200,
        {"status": str, "run_id": str, "metrics": dict, "model_path": str, "mlflow_ui": str},
    )

    assert payload["mlflow_ui"] == f"http://mlflow.test/#/experiments/{experiment_id}/runs/r1"
