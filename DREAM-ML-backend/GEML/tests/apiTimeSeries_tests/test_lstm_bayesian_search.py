"""The LSTM Bayesian search works after other trainings in the same process (#190).

Every trial used to set the number of TensorFlow threads, which TensorFlow refuses once it
is initialized. The search then failed if the server had already trained an LSTM. These
tests train real networks, kept very small.
"""
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from apiTimeSeries import train

pytestmark = [pytest.mark.integration, pytest.mark.slow]

MANUAL = {
    "hyperparameter_search_strategy": "manual",
    "manual_params": {
        "lstm_units": [2], "dropout_rate": 0.1, "recurrent_dropout_rate": 0.1,
        "learning_rate": 0.01, "batch_size": 16, "epochs": 1,
    },
}
BAYESIAN = {
    "hyperparameter_search_strategy": "bayesian",
    "bayesian_config": {
        "n_trials": 3,
        "n_initial_points": 2,
        "param_ranges": {
            "lstm_units": {"choices": [2, 4]},
            "batch_size": {"choices": [16, 32]},
            "epochs": {"min": 1, "max": 2},
            "time_steps": {"min": 3, "max": 6},
        },
    },
}


@pytest.fixture
def train_lstm(tmp_path, monkeypatch):
    """Train an LSTM with the given search options and return the result."""
    monkeypatch.setattr(train, "mlflow", MagicMock())
    monkeypatch.setattr(train, "log_energy_metrics", lambda tracker: (0.0, 0.0))
    monkeypatch.setattr(train, "EmissionsTracker", MagicMock())
    path = tmp_path / "series.csv"
    # The search needs more than 50 rows in each split: 400 days leave 60 for validation and test.
    step = np.arange(400)
    pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=400, freq="D"),
        "value": 10 + np.sin(step / 3),
    }).to_csv(path, index=False)

    def run(options):
        data = {
            "date_col_name": "date",
            "target_variable": "value",
            "input_features": ["value"],
            "model_name": "BayesianSearch",
            "forecast_horizon": 1,
            "sequence_length": 5,
            **options,
        }
        return train.train_lstm_model(str(path), data, str(tmp_path))

    return run


def tensorflow_threads():
    threading = tf.config.threading
    return (
        threading.get_intra_op_parallelism_threads(),
        threading.get_inter_op_parallelism_threads(),
    )


def test_bayesian_search_works_after_another_training(train_lstm):
    train_lstm(MANUAL)
    threads = tensorflow_threads()

    result = train_lstm(BAYESIAN)

    assert result["status"] == "success"
    assert tensorflow_threads() == threads


def test_two_equal_bayesian_searches_give_the_same_result(train_lstm):
    first = train_lstm(BAYESIAN)
    second = train_lstm(BAYESIAN)

    assert second["best_params"] == first["best_params"]
    assert second["val_metrics"] == pytest.approx(first["val_metrics"])
    assert second["test_metrics"] == pytest.approx(first["test_metrics"])
