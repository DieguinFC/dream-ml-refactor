"""Replay of a classification pipeline through `run_pipeline_logic` (#128).

Git, DVC and MLflow run for real in a temporary EXPERIMENTS_DIR. A source experiment is
built with the real workflow functions (create, init DVC, remote, cleaning), so that the
replay can `dvc get` its raw CSV. The replay then runs cleaning, EDA, encoding and
logistic regression training on a 60-row dataset. Sweetviz also runs for real, so a
replay that finishes also shows that the EDA step leaves NumPy's error state alone
(#110). Only ydata-profiling is replaced, because its correlation report is slow and
nothing here depends on it. CodeCarbon is disabled for the whole suite in conftest.py.

`data/pipeline_config_classification.json` is an example of the config the app writes.
The replay input comes from it, and the config the replay produces must have the same
steps and the same top-level keys in each step, so that a later change to the format is
noticed. Nested keys are not compared. The spelling `carbon_emission__kg` in three
steps and `carbon_emission_kg` in the training step is how the services write it.
"""
import csv
import io
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from mlflow.tracking import MlflowClient

from api import services

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.requires_dvc]

REAL_RUN = subprocess.run
EXAMPLE = Path(__file__).parent / "data" / "pipeline_config_classification.json"
STEPS = ["data_cleaning", "generate_eda", "data_encoding", "train_logistic_regression"]


def dataset_csv():
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["x1", "x2", "target"])
    for i in range(60):
        writer.writerow([round(i / 10 + (i % 2) * 0.5, 2), (i * 3) % 5, i % 2])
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
    created = services.create_experiment_logic(str(base_dir))
    folder = created["experiment_dir"]
    services.init_dvc_logic(folder)
    services.configure_dvc_remote_logic(folder)
    services.upload_and_clean_csv_logic(
        csv_file=SimpleUploadedFile("data.csv", dataset_csv()),
        experiment_dir=folder,
        eliminar_duplicados=False,
        filtrar_outliers=False,
        relleno_valores_numericos="dejar",
        valor_imputacion=None,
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
    numpy_errors = np.geterr()

    result = services.run_pipeline_logic({"pipeline_config": config})

    assert np.geterr() == numpy_errors  # Sweetviz leaves NumPy's error state alone (#110)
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
        result["eda"]["sweetviz_report_path"],
        result["training"]["model_path"],
    ):
        assert os.path.isfile(os.path.join(folder, relative)), relative
    assert os.path.isfile(result["summary_pdf_path"])

    # The new experiment's config has the steps in order and the keys of the example.
    produced = json.loads(Path(folder, "pipeline_config.json").read_text())
    assert [step["step"] for step in produced["steps"]] == STEPS
    assert shape(produced) == expected_shape

    # The config of each step is versioned with DVC and committed, in step order.
    config_commits = [s for s in git_subjects(folder) if s.startswith("Update pipeline_config.json after")]
    assert config_commits == [
        "Update pipeline_config.json after data_cleaning step with cleaning report",
        "Update pipeline_config.json after generate_eda step",
        "Update pipeline_config.json after data_encoding step",
    ]
    assert any(s.startswith("[DVC] Add model") for s in git_subjects(folder))


def test_replay_creates_its_own_mlflow_experiment_and_runs(base_dir, source_experiment):
    config = example_config()
    config["experiment_name"] = source_experiment

    result = services.run_pipeline_logic({"pipeline_config": config})

    client = MlflowClient(tracking_uri=f"sqlite:///{(base_dir / 'shared_mlflow.db').as_posix()}")
    experiment = client.get_experiment_by_name(os.path.basename(result["experiment_dir"]))
    runs = client.search_runs([experiment.experiment_id])
    assert all(run.info.status == "FINISHED" for run in runs)
    assert {run.data.params.get("step") for run in runs} >= {"data_cleaning", "data_encoding", "logistic_training"}
    training = next(run for run in runs if run.data.params.get("step") == "logistic_training")
    assert training.data.tags["mlflow.note.content"] == "Entrenamiento logistic"
    assert training.data.tags["training_phase"] == "completed"
    # The source experiment keeps its own runs.
    assert client.get_experiment_by_name(source_experiment).experiment_id != experiment.experiment_id


@pytest.mark.parametrize("step, run_step, hyperparameters", [
    ("train_logistic_regression", "logistic_training", {"C": 0.5, "max_iter": 200, "solver": "liblinear"}),
    (
        "train_mlp_model",
        "mlp_training",
        {"hidden_layer_sizes": [6, 3], "activation": "tanh", "solver": "adam", "max_iter": 150},
    ),
])
def test_replay_trains_with_the_recorded_hyperparameters(
    base_dir, source_experiment, step, run_step, hyperparameters
):
    """None of the values is the default one, so a name that is not read is noticed (#196)."""
    config = example_config()
    config["experiment_name"] = source_experiment
    config["steps"] = [recorded for recorded in config["steps"] if recorded["step"] != "generate_eda"]
    config["steps"][-1].update(step=step, problem_type="binary", hyperparameters=dict(hyperparameters))

    result = services.run_pipeline_logic({"pipeline_config": config})

    folder = result["experiment_dir"]
    training = json.loads(Path(folder, "pipeline_config.json").read_text())["steps"][-1]
    assert training["step"] == step
    assert training["hyperparameters"] == hyperparameters

    client = MlflowClient(tracking_uri=f"sqlite:///{(base_dir / 'shared_mlflow.db').as_posix()}")
    experiment = client.get_experiment_by_name(os.path.basename(folder))
    runs = client.search_runs([experiment.experiment_id])
    params = next(run.data.params for run in runs if run.data.params.get("step") == run_step)
    assert {name: params[name] for name in hyperparameters} == {
        name: str(value) for name, value in hyperparameters.items()
    }


def test_replay_without_steps_is_rejected_before_creating_anything(base_dir):
    with pytest.raises(ValueError, match="steps"):
        services.run_pipeline_logic({"pipeline_config": {}})

    assert not any(path.is_dir() for path in base_dir.iterdir())


def test_replay_fails_with_a_runtime_error_when_dvc_get_fails(base_dir, monkeypatch):
    def run(cmd, *args, **kwargs):
        if cmd[:2] == ["dvc", "get"]:
            raise subprocess.CalledProcessError(1, cmd)
        return REAL_RUN(cmd, *args, **kwargs)

    monkeypatch.setattr(services.subprocess, "run", run)
    config = {"experiment_name": "Exp_old", "steps": [{"outputs": {"raw_data": {"path": "raw/data.csv"}}}]}

    with pytest.raises(RuntimeError, match="dvc get"):
        services.run_pipeline_logic({"pipeline_config": config})
