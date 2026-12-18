"""A classification step that fails inside its MLflow run must leave no run behind (#117).

Each of the four steps (cleaning, EDA, encoding, training) is made to fail after its run
has started, with real MLflow and a real experiment folder. After the failure there must
be no active run, the step's run must be FAILED, and the next request must be able to
start its own run, which is the symptom in the issue.

Training also has a failure handler of its own. It used to end the run by hand and then
set a tag, which opened a second run in MLflow's "Default" experiment. The tag now goes
to the run of the step and no run is created outside the experiment.
"""
import os

import mlflow
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from mlflow.tracking import MlflowClient

from api import services

pytestmark = [pytest.mark.integration, pytest.mark.requires_mlflow, pytest.mark.requires_dvc]

DEFAULT_EXPERIMENT_ID = "0"


def boom(*args, **kwargs):
    raise RuntimeError("boom")


@pytest.fixture
def experiment(tmp_path, isolated_mlflow):
    """A real experiment folder, with Git, DVC and its MLflow experiment."""
    base = tmp_path / "experimentos"
    base.mkdir()
    created = services.create_experiment_logic(str(base))
    services.init_dvc_logic(created["experiment_dir"])
    services.configure_dvc_remote_logic(created["experiment_dir"])
    return created["experiment_dir"], created["experiment_name"], base


def csv_file(name="data.csv"):
    return SimpleUploadedFile(name, b"a,b\n1,2\n3,4\n5,6\n")


def client_for(base):
    return MlflowClient(tracking_uri=f"sqlite:///{(base / 'shared_mlflow.db').as_posix()}")


def assert_failed_run_left_nothing_behind(experiment):
    _, name, base = experiment
    client = client_for(base)
    experiment_id = client.get_experiment_by_name(name).experiment_id

    assert mlflow.active_run() is None
    runs = client.search_runs([experiment_id])
    assert [run.info.status for run in runs] == ["FAILED"]
    # The next request starts its own run without "already active".
    with mlflow.start_run(experiment_id=experiment_id):
        pass
    assert mlflow.active_run() is None
    return client, runs[0]


def test_failed_cleaning_leaves_no_active_run(experiment, monkeypatch):
    folder, _, _ = experiment
    monkeypatch.setattr(services, "log_param", boom)

    with pytest.raises(RuntimeError, match="boom"):
        services.upload_and_clean_csv_logic(
            csv_file=csv_file(),
            experiment_dir=folder,
            eliminar_duplicados=False,
            filtrar_outliers=False,
            relleno_valores_numericos="dejar",
            valor_imputacion=None,
        )

    assert_failed_run_left_nothing_behind(experiment)


def test_failed_eda_leaves_no_active_run(experiment, monkeypatch):
    folder, _, _ = experiment
    processed = os.path.join(folder, "processed")
    reports = os.path.join(folder, "eda_reports")
    os.makedirs(processed, exist_ok=True)
    os.makedirs(reports, exist_ok=True)
    with open(os.path.join(processed, "processed_eda_data.csv"), "w") as f:
        f.write("a,b\n1,2\n3,4\n5,6\n")
    # Existing reports are reused, so only the run itself is exercised.
    for report in ("ydata_report_eda.html", "sweetviz_report_eda.html"):
        with open(os.path.join(reports, report), "w") as f:
            f.write("<html></html>")
    monkeypatch.setattr(services, "log_param", boom)

    with pytest.raises(RuntimeError, match="boom"):
        services.generate_eda_logic(dataset_type="eda", experiment_dir=folder, run_id="")

    assert_failed_run_left_nothing_behind(experiment)


def test_failed_encoding_leaves_no_active_run(experiment, monkeypatch):
    folder, _, _ = experiment
    monkeypatch.setattr(services, "log_param", boom)

    with pytest.raises(RuntimeError, match="boom"):
        services.encode_csv_logic(
            csv_file=csv_file(),
            experiment_dir=folder,
            input_features=["a"],
            target_variables=["b"],
            apply_target_ohe=False,
            apply_target_label=False,
        )

    assert_failed_run_left_nothing_behind(experiment)


def test_failed_training_leaves_no_active_run_and_no_stray_run(experiment, monkeypatch):
    folder, _, _ = experiment
    monkeypatch.setattr(services, "train_logistic_regression_model", boom)

    with pytest.raises(RuntimeError, match="Error en el proceso de entrenamiento: boom"):
        services.train_model_logic(
            dataset_file=csv_file(),
            data={
                "experiment_dir": folder,
                "algorithm": "logistic",
                "input_features": ["a"],
                "target_variable": "b",
            },
        )

    client, run = assert_failed_run_left_nothing_behind(experiment)
    # The failure tag lands on the run of the step, and nothing is created in "Default".
    assert run.data.tags["training_status"] == "failed"
    assert client.search_runs([DEFAULT_EXPERIMENT_ID]) == []
