"""Bayesian training with n_trials not above n_initial_points is refused with 400 (#115).

It used to answer 500: the check ran inside the MLflow run, whose failure handler turns
every error into a RuntimeError. By then the dataset was already committed to the
experiment and a FAILED run was left behind. Requests go through the real URL, with a real
experiment folder, Git, DVC and MLflow.
"""
import json
import os
import subprocess

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from mlflow.tracking import MlflowClient

from api import services

pytestmark = [
    pytest.mark.integration,
    pytest.mark.requires_mlflow,
    pytest.mark.requires_dvc,
    pytest.mark.django_db,
]

TRAINERS = {
    "logistic": "train_logistic_regression_model",
    "mlp": "train_mlp_model",
    "xgboost": "train_xgboost_model",
}


@pytest.fixture
def experiment(tmp_path, settings, monkeypatch, isolated_mlflow):
    settings.EXPERIMENTS_DIR = str(tmp_path)
    monkeypatch.setenv("EXPERIMENTS_DIR", str(tmp_path))
    created = services.create_experiment_logic(str(tmp_path))
    services.init_dvc_logic(created["experiment_dir"])
    services.configure_dvc_remote_logic(created["experiment_dir"])
    return created


@pytest.fixture
def trained(monkeypatch):
    """Replace the three trainers and keep the algorithm and data each one was called with."""
    calls = []
    for algorithm, name in TRAINERS.items():
        def fake(dataset_path, data, experiment_dir, algorithm=algorithm):
            calls.append((algorithm, data["bayesian_config"]))
            return {"val_metrics": {"accuracy": 0.9}, "test_metrics": {}, "model_path": None}

        monkeypatch.setattr(services, name, fake)
    return calls


def train(client, experiment, algorithm, bayesian_config):
    data = {
        "experiment_dir": experiment["experiment_dir"],
        "algorithm": algorithm,
        "hyperparameter_search_strategy": "bayesian",
        "bayesian_config": bayesian_config,
    }
    file = SimpleUploadedFile("data.csv", b"a,b\n1,0\n2,1\n", content_type="text/csv")
    return client.post("/api/train-model/", {"file": file, "data": json.dumps(data)})


def runs(experiment):
    return MlflowClient().search_runs([experiment["mlflow_experiment_id"]])


def head(experiment):
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=experiment["experiment_dir"],
        check=True, capture_output=True, text=True,
    ).stdout


@pytest.mark.parametrize("algorithm", TRAINERS)
@pytest.mark.parametrize(
    "config, reason",
    [
        ({"n_trials": 5, "n_initial_points": 5}, "n_initial_points (5) must be less than n_trials (5)"),
        ({"n_trials": 5, "n_initial_points": 8}, "n_initial_points (8) must be less than n_trials (5)"),
        ({"n_trials": 5}, "n_initial_points (10) must be less than n_trials (5)"),
        ({"n_trials": 0, "n_initial_points": 1}, "n_trials must be at least 1, got 0"),
    ],
    ids=["equal", "lower", "default initial points", "no trials"],
)
def test_unusable_trials_answer_400_and_leave_nothing(
    client, experiment, trained, algorithm, config, reason
):
    commit = head(experiment)

    response = train(client, experiment, algorithm, config)

    assert response.status_code == 400
    assert response.json() == {
        "status": "error",
        "message": "Error en parámetros de entrada",
        "error_details": reason,
    }
    assert trained == []
    assert runs(experiment) == []
    assert head(experiment) == commit
    assert not os.path.exists(os.path.join(experiment["experiment_dir"], "trained"))


@pytest.mark.parametrize("algorithm", TRAINERS)
def test_usable_trials_reach_the_training(client, experiment, trained, algorithm):
    config = {"n_trials": 6, "n_initial_points": 5}

    response = train(client, experiment, algorithm, config)

    assert response.status_code == 200
    assert response.json()["metrics"] == {"accuracy": 0.9}
    assert trained == [(algorithm, config)]
    assert [run.info.status for run in runs(experiment)] == ["FINISHED"]
