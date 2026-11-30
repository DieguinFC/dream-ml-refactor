"""Characterization tests for the MLP manual random search in api.train.

They pin the arguments each candidate MLPClassifier receives, the best_* params
logged to MLflow and the best params saved in pipeline_config.json.
"""
import json
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.neural_network import MLPClassifier

from api.train import SEED, train_mlp_model

N_ITERATIONS = 3
EXPECTED_MODEL_KWARGS = {
    "hidden_layer_sizes",
    "activation",
    "solver",
    "learning_rate_init",
    "max_iter",
    "random_state",
    "shuffle",
    "verbose",
}


@pytest.fixture
def dataset_path(tmp_path):
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(120, 3))
    df = pd.DataFrame(X, columns=["f0", "f1", "f2"])
    df["target"] = (X[:, 0] + X[:, 1] > 0).astype(int)
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def random_search_run(dataset_path, tmp_path):
    """Run train_mlp_model with a random search and capture what it passes on."""
    experiment_dir = tmp_path / "experiment"
    data = {
        "input_features": ["f0", "f1", "f2"],
        "target_variable": "target",
        "problem_type": "binary",
        "hyperparameter_search_strategy": "random",
        "n_random_iterations": N_ITERATIONS,
        "random_search_params": {
            "hidden_layer_sizes_options": [[4]],
            "max_iter_range": [20, 30],
        },
        "model_name": "TestMLPRandom",
    }
    model_calls = []

    def spy_mlp(*args, **kwargs):
        model_calls.append((args, kwargs))
        return MLPClassifier(*args, **kwargs)

    tracker = MagicMock(_total_energy=0.0, final_emissions=0.0)
    with patch("api.train.mlflow") as mock_mlflow, \
            patch("api.train.MlflowClient"), \
            patch("api.train.EmissionsTracker", return_value=tracker), \
            patch("api.train.MLPClassifier", side_effect=spy_mlp):
        mock_mlflow.active_run.return_value.info.run_id = "run-123"
        train_mlp_model(dataset_path, data, str(experiment_dir))

    logged_params = {}
    for call in mock_mlflow.log_params.call_args_list:
        logged_params.update(call.args[0])
    with open(experiment_dir / "pipeline_config.json") as f:
        pipeline_config = json.load(f)

    return model_calls, logged_params, pipeline_config


@pytest.mark.unit
def test_each_candidate_gets_the_seed_and_the_sampled_params(random_search_run):
    model_calls, _, _ = random_search_run

    assert len(model_calls) == N_ITERATIONS
    for args, kwargs in model_calls:
        assert args == ()
        assert set(kwargs) == EXPECTED_MODEL_KWARGS
        assert kwargs["random_state"] == SEED
        assert kwargs["shuffle"] is False
        assert kwargs["hidden_layer_sizes"] == (4,)
        assert 20 <= kwargs["max_iter"] <= 30


@pytest.mark.unit
def test_best_params_logged_to_mlflow_keep_the_seed(random_search_run):
    _, logged_params, _ = random_search_run

    best_keys = {key for key in logged_params if key.startswith("best_")}
    assert best_keys == {
        "best_hidden_layer_sizes",
        "best_activation",
        "best_solver",
        "best_learning_rate_init",
        "best_max_iter",
        "best_random_state",
        "best_shuffle",
    }
    assert logged_params["best_random_state"] == SEED
    assert logged_params["best_shuffle"] is False


@pytest.mark.unit
def test_pipeline_config_saves_the_seed_in_the_best_params(random_search_run):
    _, _, pipeline_config = random_search_run

    step = pipeline_config["steps"][-1]
    best_params = step["random_search"]["best_params"]
    assert best_params["random_state"] == SEED
    assert best_params["shuffle"] is False
    assert "val_accuracy" in best_params
    assert step["hyperparameters"] == best_params
