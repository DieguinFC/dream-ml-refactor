"""Reference metrics of the time-series algorithms (#178) and their searches (#183).

ARIMA, XGBoost, LSTM and PatchTSMixer are really trained, in manual mode, on a short fixed
series. Their validation and test metrics are compared with `data/reference_metrics.json`,
so that moving the training code cannot change its results unnoticed. Only the model
registry is replaced. The same is done with short grid, random and Bayesian searches;
PatchTSMixer only has the manual mode.

The stored values were measured in CI, where the comparison runs. Do not update them to
make a refactor pass: they only change together with a dependency upgrade or a fix that
changes the results on purpose. Every test adds its metrics to the JUnit report of the
backend job, and a failure prints them ready to be stored.
"""
import json
import math
import random
from pathlib import Path
from unittest.mock import MagicMock

import mlflow
import mlflow.keras  # replaces the lazy loader, so that log_model can be patched
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
import torch
from transformers import set_seed

from apiTimeSeries import train

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.requires_mlflow]

REFERENCE = json.loads((Path(__file__).parent / "data" / "reference_metrics.json").read_text())
METRICS = {f"{split}_{name}" for split in ("val", "test") for name in ("rmse", "mae", "mape")}

TRAINERS = {
    "arima": train.train_arima_model,
    "xgboost": train.train_xgboost_model,
    "lstm": train.train_lstm_model,
    "patchtsmixer": train.train_patchtsmixer_model,
}
OPTIONS = {
    "arima": {"input_features": ["x"]},
    "xgboost": {"input_features": ["x", "season"], "forecast_horizon": 1},
    "lstm": {
        "input_features": ["value", "x"], "forecast_horizon": 1,
        "sequence_length": 10, "early_stopping_patience": 20,
    },
    "patchtsmixer": {"patchtsmixer_channels": ["value", "x"], "forecast_horizon": 8},
}
PARAMS = {
    "arima": {"p": 2, "d": 0, "q": 1},
    "xgboost": {"n_estimators": 60, "max_depth": 3, "learning_rate": 0.1},
    "lstm": {
        "lstm_units": [8], "dropout_rate": 0.1, "recurrent_dropout_rate": 0.1,
        "learning_rate": 0.01, "batch_size": 16, "epochs": 20,
    },
    "patchtsmixer": {
        "context_length": 32, "patch_length": 8, "d_model": 8, "num_layers": 2,
        "learning_rate": 0.01, "batch_size": 16, "epochs": 3, "early_stopping_patience": 2,
    },
}
# One hyperparameter per algorithm, far enough from PARAMS to change the metrics.
CHANGED = {
    "arima": {"p": 1},
    "xgboost": {"max_depth": 1},
    "lstm": {"lstm_units": [2]},
    "patchtsmixer": {"d_model": 4},
}

ARIMA_RANGES = {
    "p": {"min": 1, "max": 2},
    "q": {"min": 0, "max": 1},
    "trend": {"choices": ["n", "c"]},
    "enforce_stationarity": {"choices": [True]},
    "enforce_invertibility": {"choices": [True]},
}
LSTM_RANGES = {
    "lstm_units": {"choices": [4, 8]},
    "learning_rate": {"min": 0.005, "max": 0.02},
    "batch_size": {"choices": [16]},
    "epochs": {"min": 5, "max": 10},
    "time_steps": {"min": 5, "max": 8},
}
SEARCHES = {
    "arima_grid": {"grid_search": {"p": [1, 2], "d": [0], "q": [0, 1]}},
    # Without features: this search ignores them, so fixing that will not change these values.
    "arima_random": {
        "input_features": [],
        "n_random_iterations": 4,
        "random_search_params": {"p_range": [1, 4], "d_range": [0, 1], "q_range": [0, 2]},
    },
    "arima_bayesian": {
        "bayesian_config": {"n_trials": 6, "n_initial_points": 3, "param_ranges": ARIMA_RANGES},
    },
    "xgboost_grid": {},  # its 81 combinations are fixed in the code
    "xgboost_random": {
        "n_random_iterations": 5,
        "random_search_params": {"n_estimators_range": [20, 60]},
    },
    "xgboost_bayesian": {
        "bayesian_config": {
            "n_trials": 8, "n_initial_points": 4,
            "param_ranges": {"n_estimators": {"min": 20, "max": 60}},
        },
    },
    "lstm_grid": {
        "grid_search_params": {
            "lstm_units_options": [[4], [8]], "dropout_rate_options": [0.1],
            "recurrent_dropout_rate_options": [0.1], "learning_rate_options": [0.01],
            "batch_size_options": [16], "epochs_options": [10],
        },
    },
    "lstm_random": {
        "n_random_iterations": 3,
        "random_search_params": {
            "lstm_units_options": [[4], [8]], "learning_rate_range": [0.005, 0.02],
            "batch_size_options": [16], "epochs_range": [5, 10],
        },
    },
    # It needs more than 50 validation rows; the default split leaves 45 of the 300.
    "lstm_bayesian": {
        "split_ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
        "bayesian_config": {"n_trials": 4, "n_initial_points": 2, "param_ranges": LSTM_RANGES},
    },
}
# One search setting per algorithm that leads to a clearly different model.
CHANGED_SEARCHES = {
    "arima_grid": {"grid_search": {"p": [1], "d": [1], "q": [0]}},
    "xgboost_random": {"random_search_params": {"n_estimators_range": [2, 4]}},
    "lstm_random": {"random_search_params": {"lstm_units_options": [[2]], "epochs_range": [2, 3]}},
}


def dataset():
    """300 days with a trend, a 20-day season and the effect of the previous `x`, plus noise.

    All values stay away from zero, where MAPE is unstable.
    """
    rng = np.random.default_rng(42)
    step = np.arange(300)
    x = rng.normal(loc=5, size=300)
    noise = rng.normal(scale=0.3, size=300)
    value = 8 + 0.005 * step + 2 * np.sin(2 * np.pi * step / 20) + np.roll(x - 5, 1) + noise
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=300, freq="D"),
        "value": value,
        "x": x,
        "season": 5 + 2 * np.cos(2 * np.pi * step / 20),
    })


def cpu_model():
    """Name the CPU of the CI machine: floating-point results can depend on it."""
    info = Path("/proc/cpuinfo")
    lines = info.read_text().splitlines() if info.exists() else []
    return next((line.split(":")[1].strip() for line in lines if "model name" in line), "unknown")


@pytest.fixture
def measure(tmp_path, isolated_mlflow, monkeypatch, record_property):
    """Train an algorithm, report its metrics and return them."""
    monkeypatch.setattr(mlflow.sklearn, "log_model", MagicMock())
    monkeypatch.setattr(mlflow.keras, "log_model", MagicMock())
    monkeypatch.setattr(train, "MlflowClient", MagicMock())
    path = tmp_path / "series.csv"
    dataset().to_csv(path, index=False)
    experiment_dir = tmp_path / "experiment"
    experiment_dir.mkdir()  # train_lstm_model expects it to exist, as in the application

    def run(algorithm, search=None, **changed):
        data = {
            "date_col_name": "date",
            "target_variable": "value",
            "model_name": "Reference",
            "hyperparameter_search_strategy": "manual",
            "manual_params": {**PARAMS[algorithm], **changed},
            **OPTIONS[algorithm],
            **(search or {}),
        }
        # PatchTSMixer does not reset the seeds when its training starts.
        set_seed(train.SEED)
        mlflow.set_experiment("reference-metrics")
        with mlflow.start_run():
            result = TRAINERS[algorithm](str(path), data, str(experiment_dir))
        obtained = {**result["val_metrics"], **result["test_metrics"]}
        # ARIMA and XGBoost return None, without raising, when their evaluation fails.
        assert None not in obtained.values(), f"Missing metrics: {obtained}"
        metrics = {name: float(value) for name, value in sorted(obtained.items())}
        record_property("metrics", json.dumps(metrics))
        record_property("best_params", str(result.get("best_params")))
        record_property("cpu", cpu_model())
        return metrics

    return run


def differences(algorithm, obtained):
    """Describe each metric outside the relative tolerance of its algorithm."""
    tolerance = REFERENCE["tolerance"][algorithm]
    expected = REFERENCE["metrics"].get(algorithm, {})
    return [
        f"{name}: expected {expected.get(name)}, obtained {obtained.get(name)}"
        for name in sorted({*expected, *obtained})
        if not math.isclose(
            obtained.get(name, math.nan), expected.get(name, math.nan), rel_tol=tolerance
        )
    ]


def assert_matches(algorithm, obtained):
    found = differences(algorithm, obtained)
    if found:
        stored = json.dumps({algorithm: obtained}, indent=2)
        pytest.fail("\n".join([f"{algorithm} changed", *found, "Obtained:", stored]), pytrace=False)


@pytest.mark.parametrize("algorithm", TRAINERS)
def test_metrics_match_the_reference(measure, algorithm):
    obtained = measure(algorithm)

    assert METRICS <= set(obtained)
    assert_matches(algorithm, obtained)


@pytest.mark.parametrize("algorithm", CHANGED)
def test_a_changed_hyperparameter_is_noticed(measure, algorithm):
    obtained = measure(algorithm, **CHANGED[algorithm])

    assert algorithm in REFERENCE["metrics"], f"No reference for {algorithm}. Obtained: {obtained}"
    assert differences(algorithm, obtained), f"The change went unnoticed: {obtained}"


def test_patchtsmixer_does_not_depend_on_previous_random_numbers(measure):
    random.random()
    np.random.random(10)
    torch.rand(10)

    assert_matches("patchtsmixer", measure("patchtsmixer"))


def measure_search(measure, case, **changed):
    algorithm, strategy = case.split("_")
    search = {"hyperparameter_search_strategy": strategy, **SEARCHES[case], **changed}
    return measure(algorithm, search)


@pytest.mark.parametrize("case", SEARCHES)
def test_search_metrics_match_the_reference(measure, case):
    obtained = measure_search(measure, case)

    assert METRICS <= set(obtained)
    assert_matches(case, obtained)


@pytest.mark.parametrize("case", CHANGED_SEARCHES)
def test_a_changed_search_setting_is_noticed(measure, case):
    obtained = measure_search(measure, case, **CHANGED_SEARCHES[case])

    assert case in REFERENCE["metrics"], f"No reference for {case}. Obtained: {obtained}"
    assert differences(case, obtained), f"The change went unnoticed: {obtained}"
