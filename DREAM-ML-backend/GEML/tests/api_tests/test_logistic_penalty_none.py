"""Hyperparameter search of logistic regression with ``penalty`` "none" (#168).

The API and the frontend name the option "none", but scikit-learn expects ``None``.
Models are really trained here; only the model registry is replaced.
"""
import json
import pickle
from unittest.mock import MagicMock

import mlflow
import mlflow.sklearn  # replaces the lazy loader, so that log_model can be patched
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from api import train

pytestmark = [pytest.mark.integration, pytest.mark.requires_mlflow]

FEATURES = ["f0", "f1", "f2"]

# solver, penalty that must be recorded, penalty of the trained scikit-learn model
SOLVERS = [
    ("lbfgs", "none", None),
    ("saga", "none", None),
    ("liblinear", "l2", "l2"),  # liblinear cannot train without a penalty
]


@pytest.fixture
def run_training(tmp_path, isolated_mlflow, monkeypatch):
    """Train with the given search options; return the response, run and saved step."""
    monkeypatch.setattr(train.mlflow.sklearn, "log_model", MagicMock())
    monkeypatch.setattr(train, "MlflowClient", MagicMock())

    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, len(FEATURES)))
    frame = pd.DataFrame(x, columns=FEATURES)
    frame["target"] = (x[:, 0] + rng.normal(scale=0.5, size=120) > 0).astype(int)
    dataset = tmp_path / "data.csv"
    frame.to_csv(dataset, index=False)
    folder = tmp_path / "experiment"

    def run(**search):
        data = {
            "input_features": FEATURES,
            "target_variable": "target",
            "model_name": "PenaltyNone",
            **search,
        }
        mlflow.set_experiment("penalty-none")
        with mlflow.start_run() as active:
            result = train.train_logistic_regression_model(str(dataset), data, str(folder))
        logged = MlflowClient().get_run(active.info.run_id).data.params
        step = json.loads((folder / "pipeline_config.json").read_text())["steps"][-1]
        return result, logged, step

    return run


def check(outcome, recorded, trained):
    result, logged, step = outcome
    with open(result["model_path"], "rb") as f:
        model = pickle.load(f)

    assert model.get_params()["penalty"] == trained
    assert logged["best_penalty"] == recorded
    assert step["hyperparameters"]["penalty"] == recorded
    assert result["status"] == "Entrenamiento completado"
    assert {"val_metrics", "test_metrics", "model_path", "run_id"} <= set(result)


@pytest.mark.parametrize("solver, recorded, trained", SOLVERS)
def test_bayesian_search_trains_with_penalty_none(run_training, solver, recorded, trained):
    outcome = run_training(
        hyperparameter_search_strategy="bayesian",
        bayesian_config={"n_trials": 3, "n_initial_points": 1},
        bayesian_search_params={
            "solver": {"type": "categorical", "choices": [solver]},
            "penalty": {"type": "categorical", "choices": ["none"]},
        },
    )

    check(outcome, recorded, trained)
    assert outcome[2]["bayesian_search"]["best_params"]["penalty"] == recorded


@pytest.mark.parametrize("solver, recorded, trained", SOLVERS)
def test_random_search_trains_with_penalty_none(run_training, solver, recorded, trained):
    outcome = run_training(
        hyperparameter_search_strategy="random",
        n_random_iterations=3,
        random_search_params={"solver_options": [solver], "penalty_options": ["none"]},
    )

    check(outcome, recorded, trained)
    assert outcome[2]["random_search"]["best_params"]["penalty"] == recorded


@pytest.mark.parametrize(
    "solver, penalty, expected",
    [
        ("lbfgs", "l2", "l2"),
        ("lbfgs", "l1", "l2"),
        ("lbfgs", "none", "none"),
        ("liblinear", "l1", "l1"),
        ("liblinear", "none", "l2"),
        ("saga", "l1", "l1"),
        ("saga", "none", "none"),
    ],
)
def test_effective_penalty_by_solver(solver, penalty, expected):
    assert train.effective_logistic_penalty(solver, penalty) == expected
