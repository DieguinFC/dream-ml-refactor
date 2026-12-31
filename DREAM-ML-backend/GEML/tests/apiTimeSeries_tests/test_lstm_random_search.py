"""The LSTM random search tries different hyperparameters in each iteration (#184).

Every iteration used to create its own generator with the same seed, so the whole search
trained one configuration. These tests go through `train_lstm_model` and stop each
iteration when the network would be built: they check what the search tries, without
training anything.
"""
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from apiTimeSeries import train

pytestmark = pytest.mark.integration

RANGES = {
    "lstm_units_options": [[4], [8]],
    "dropout_rate_range": [0.4, 0.5],
    "recurrent_dropout_rate_range": [0.0, 0.05],
    "learning_rate_range": [0.02, 0.05],
    "batch_size_options": [8, 24],
    "epochs_range": [2, 6],
}


@pytest.fixture
def search(tmp_path, monkeypatch):
    """Run a random search and return the hyperparameters of each iteration."""
    path = tmp_path / "series.csv"
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    pd.DataFrame({"date": dates, "value": np.arange(100.0)}).to_csv(path, index=False)
    monkeypatch.setattr(train, "mlflow", MagicMock())
    monkeypatch.setattr(train, "EmissionsTracker", MagicMock())

    def run(iterations, ranges):
        tried = []

        def stop_before_training(params, input_shape):
            tried.append(params)
            raise RuntimeError("Stopped before training")

        monkeypatch.setattr(train, "build_lstm_model", stop_before_training)
        data = {
            "date_col_name": "date",
            "target_variable": "value",
            "input_features": ["value"],
            "model_name": "RandomSearch",
            "hyperparameter_search_strategy": "random",
            "n_random_iterations": iterations,
            "random_search_params": ranges,
        }
        # The search skips an iteration that fails, and fails at the end if all of them did.
        with pytest.raises(RuntimeError, match="No se pudo entrenar ningún modelo"):
            train.train_lstm_model(str(path), data, str(tmp_path))
        return tried

    return run


def test_each_iteration_tries_different_hyperparameters(search):
    tried = search(5, {})

    assert len(tried) == 5
    assert len({str(params) for params in tried}) == 5


def test_the_same_search_tries_the_same_sequence(search):
    first = search(5, {})
    second = search(5, {})

    assert second == first


def test_every_iteration_respects_the_ranges_of_the_user(search):
    tried = search(20, RANGES)

    assert len(tried) == 20
    for params in tried:
        assert params["lstm_units"] in RANGES["lstm_units_options"]
        assert params["batch_size"] in RANGES["batch_size_options"]
        for name in ("dropout_rate", "recurrent_dropout_rate", "learning_rate", "epochs"):
            low, high = RANGES[f"{name}_range"]
            assert low <= params[name] <= high, name
