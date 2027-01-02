"""A time-series step that fails inside its MLflow run must leave no run behind (#117).

Same checks as tests/api_tests/test_mlflow_failed_steps.py, with real Git, DVC and MLflow.
Training used to end its run before tagging it, so the tag went to a second run.
"""
from pathlib import Path

import mlflow
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from mlflow.tracking import MlflowClient
from reference_experiment import FakeProfileReport

from api import services as api_services
from apiTimeSeries import services

pytestmark = [pytest.mark.integration, pytest.mark.requires_mlflow, pytest.mark.requires_dvc]

DEFAULT_EXPERIMENT_ID = "0"
CSV = "date,x,y\n2026-01-01,1,2\n2026-01-02,3,4\n2026-01-03,5,6\n"


def boom(*args, **kwargs):
    raise RuntimeError("boom")


def csv_file():
    return SimpleUploadedFile("data.csv", CSV.encode())


@pytest.fixture
def experiment(tmp_path, isolated_mlflow):
    created = api_services.create_experiment_logic(str(tmp_path))
    api_services.init_dvc_logic(created["experiment_dir"])
    api_services.configure_dvc_remote_logic(created["experiment_dir"])
    return created["experiment_dir"], created["mlflow_experiment_id"]


def clean(folder):
    services.PreProcessingService().upload_and_clean_csv_logic(
        csv_file=csv_file(), experiment_dir=folder, optional_methods=[],
    )


def generate_eda(folder):
    processed = Path(folder, "processed/processed_eda_data.csv")
    processed.parent.mkdir(exist_ok=True)
    processed.write_text(CSV)
    services.EdaService().generate_eda_logic(dataset_type="eda", experiment_dir=folder, run_id="")


def encode(folder):
    services.DataEncodingService().encode_csv_logic(
        csv_file=csv_file(), experiment_dir=folder, input_features=["x"],
        target_variables=["y"], apply_target_ohe=False, apply_target_label=False,
    )


def train(folder):
    services.TrainModelService().train_model_logic(
        dataset_file=csv_file(), data={"experiment_dir": folder, "algorithm": "xgboost"},
    )


@pytest.mark.parametrize(
    "step, broken",
    [(clean, "log_param"), (generate_eda, "log_param"), (encode, "log_param"), (train, "train_xgboost_model")],
    ids=["cleaning", "eda", "encoding", "training"],
)
def test_failed_step_leaves_no_active_run_and_no_stray_run(experiment, monkeypatch, step, broken):
    folder, experiment_id = experiment
    monkeypatch.setattr(services, broken, boom)
    # The report is generated before the run starts, and only the run is exercised here.
    monkeypatch.setattr(services, "ProfileReport", FakeProfileReport)

    with pytest.raises(RuntimeError, match="boom"):
        step(folder)

    assert mlflow.active_run() is None
    client = MlflowClient()
    runs = client.search_runs([experiment_id])
    assert [run.info.status for run in runs] == ["FAILED"]
    assert client.search_runs([DEFAULT_EXPERIMENT_ID]) == []
    if step is train:
        assert runs[0].data.tags["training_status"] == "failed"
