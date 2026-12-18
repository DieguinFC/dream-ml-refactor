"""Replay of a time-series pipeline through `PipelineService.run_pipeline_logic` (#129).

Git, DVC and MLflow run for real in a temporary EXPERIMENTS_DIR. A source experiment is
built with the real workflow functions (create, init DVC, remote, cleaning), so that the
replay can `dvc get` its raw CSV. The replay then runs cleaning, EDA, encoding and XGBoost
training (5 trees) on an 80-day series. Only ydata-profiling is replaced, because its
time-series report with five correlations is slow and nothing here depends on it.

`data/pipeline_config_timeseries.json` is an example of the config the app writes. The
replay input comes from it, and the config the replay produces must have the same steps
and the same top-level keys in each step, so that a later change to the format is
noticed. Nested keys are not compared.
"""
import csv
import io
import json
import os
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from mlflow.tracking import MlflowClient

from api.services import (
    configure_dvc_remote_logic,
    create_experiment_logic,
    init_dvc_logic,
)
from apiTimeSeries import services
from apiTimeSeries.services import PipelineService, PreProcessingService

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.requires_dvc,
              pytest.mark.requires_mlflow]

REAL_RUN = subprocess.run
EXAMPLE = Path(__file__).parent / "data" / "pipeline_config_timeseries.json"
STEPS = ["data_cleaning", "generate_eda", "data_encoding", "train_xgboost"]


def series_csv():
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["date", "x1", "y"])
    for i in range(80):
        # Consecutive days, so that pandas can infer a daily frequency.
        day = (date(2026, 1, 1) + timedelta(days=i)).isoformat()
        writer.writerow([day, round((i % 7) * 0.5, 2), round(10 + i * 0.3 + (i % 5), 2)])
    return out.getvalue().encode()


class FakeProfileReport:
    def __init__(self, df, **kwargs):
        pass

    def to_file(self, path):
        with open(path, "w") as f:
            f.write("<html>ydata report</html>")


@pytest.fixture
def base_dir(tmp_path, settings, monkeypatch, isolated_mlflow):
    base = tmp_path / "experimentos"
    base.mkdir()
    settings.EXPERIMENTS_DIR = str(base)
    monkeypatch.setenv("EXPERIMENTS_DIR", str(base))
    monkeypatch.setattr(services, "ProfileReport", FakeProfileReport)
    return base


@pytest.fixture
def source_experiment(base_dir):
    """An experiment that went through cleaning, so its raw CSV is versioned with DVC."""
    created = create_experiment_logic(str(base_dir))
    folder = created["experiment_dir"]
    init_dvc_logic(folder)
    configure_dvc_remote_logic(folder)
    PreProcessingService().upload_and_clean_csv_logic(
        csv_file=SimpleUploadedFile("series.csv", series_csv()),
        experiment_dir=folder,
        optional_methods=[],
    )
    return created["experiment_name"]


def example_config():
    return json.loads(EXAMPLE.read_text())


def shape(config):
    return set(config), [(step["step"], set(step)) for step in config["steps"]]


def git_subjects(folder):
    out = REAL_RUN(["git", "log", "--format=%s"], cwd=folder, check=True, capture_output=True, text=True)
    return out.stdout.splitlines()[::-1]


def test_replay_runs_cleaning_eda_encoding_and_training(base_dir, source_experiment):
    config = example_config()
    config["experiment_name"] = source_experiment
    # The replay edits the step dicts it receives, so take the expected shape first.
    expected_shape = shape(config)

    result = PipelineService().run_pipeline_logic({"pipeline_config": config})

    assert set(result) == {
        "status", "experiment_dir", "data_cleaning", "eda", "data_encoding", "training", "summary_pdf_path",
    }
    assert result["status"] == "Pipeline ejecutado correctamente."
    folder = result["experiment_dir"]
    assert os.path.dirname(folder) == str(base_dir)
    assert os.path.basename(folder) != source_experiment
    assert result["eda"]["success"] is True

    for relative in (
        result["data_cleaning"]["raw_file_path"],
        result["data_cleaning"]["processed_eda_path"],
        result["data_encoding"]["processed_train_path"],
        result["eda"]["ydata_report_path"],
    ):
        assert os.path.isfile(os.path.join(folder, relative)), relative
    assert os.path.isfile(result["training"]["model_path"])
    # A failed summary comes back as an "Error ..." string, so show it in the failure.
    assert os.path.isfile(result["summary_pdf_path"]), result["summary_pdf_path"]

    # The new experiment's config has the steps in order and the keys of the example.
    produced = json.loads(Path(folder, "pipeline_config.json").read_text())
    assert [step["step"] for step in produced["steps"]] == STEPS
    assert shape(produced) == expected_shape

    # Cleaning, EDA and encoding version and commit the config in step order. The training
    # step only appends to it and does not commit it, and this list pins that as it is today.
    subjects = git_subjects(folder)
    config_commits = [s for s in subjects if s.startswith("Update pipeline_config.json after")]
    assert config_commits == [
        "Update pipeline_config.json after data_cleaning step with cleaning report",
        "Update pipeline_config.json after generate_eda step",
        "Update pipeline_config.json after data_encoding step",
    ]
    assert any(s.startswith("[DVC] Add model") for s in subjects)


def test_replay_creates_its_own_mlflow_experiment_and_runs(base_dir, source_experiment):
    config = example_config()
    config["experiment_name"] = source_experiment
    source_client = MlflowClient(tracking_uri=f"sqlite:///{(base_dir / 'shared_mlflow.db').as_posix()}")
    source_id = source_client.get_experiment_by_name(source_experiment).experiment_id
    source_runs = {r.info.run_id for r in source_client.search_runs([source_id])}

    result = PipelineService().run_pipeline_logic({"pipeline_config": config})

    client = MlflowClient(tracking_uri=f"sqlite:///{(base_dir / 'shared_mlflow.db').as_posix()}")
    experiment = client.get_experiment_by_name(os.path.basename(result["experiment_dir"]))
    runs = client.search_runs([experiment.experiment_id])
    assert all(run.info.status == "FINISHED" for run in runs)
    steps = {run.data.params.get("step") for run in runs}
    assert steps >= {"data_cleaning", "generate_eda", "data_encoding", "xgboost_training"}
    training = next(run for run in runs if run.data.params.get("step") == "xgboost_training")
    assert training.data.tags["mlflow.note.content"] == "Entrenamiento xgboost"
    assert training.data.tags["training_phase"] == "completed"
    # The source experiment keeps exactly the runs it had before the replay.
    assert experiment.experiment_id != source_id
    assert {r.info.run_id for r in client.search_runs([source_id])} == source_runs


def test_replay_without_a_declared_search_strategy_fails_in_training(base_dir, source_experiment):
    """Pins today's behavior: the replay defaults the strategy to "none", which training rejects."""
    config = example_config()
    config["experiment_name"] = source_experiment
    del config["steps"][3]["hyperparameter_search_strategy"]

    with pytest.raises(RuntimeError, match="Error durante el entrenamiento.*hyperparameter_search_strategy"):
        PipelineService().run_pipeline_logic({"pipeline_config": config})


def test_replay_without_steps_is_rejected_before_creating_anything(base_dir):
    with pytest.raises(ValueError, match="steps"):
        PipelineService().run_pipeline_logic({"pipeline_config": {}})

    assert not any(path.is_dir() for path in base_dir.iterdir())


def test_replay_fails_with_a_runtime_error_when_dvc_get_fails(base_dir, monkeypatch):
    def run(cmd, *args, **kwargs):
        if cmd[:2] == ["dvc", "get"]:
            raise subprocess.CalledProcessError(1, cmd)
        return REAL_RUN(cmd, *args, **kwargs)

    monkeypatch.setattr(services.subprocess, "run", run)
    config = {"experiment_name": "Exp_old", "steps": [{"outputs": {"raw_data": {"path": "raw/series.csv"}}}]}

    with pytest.raises(RuntimeError, match="dvc get"):
        PipelineService().run_pipeline_logic({"pipeline_config": config})
