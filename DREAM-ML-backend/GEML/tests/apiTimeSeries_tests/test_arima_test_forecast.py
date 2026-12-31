"""The ARIMA test metrics compare each test date with its own forecast (#181).

The model is fitted on the train split, so its forecast starts at the validation dates.
The test split used to be compared, by position, with that part of the forecast.
"""
from unittest.mock import MagicMock

import mlflow
import mlflow.sklearn  # replaces the lazy loader, so that log_model can be patched
import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.arima.model import ARIMA

from apiTimeSeries import train

pytestmark = pytest.mark.integration

TRAIN, VAL, TEST = slice(0, 140), slice(140, 170), slice(170, 200)


def series():
    """200 days that grow 0.5 a day and follow `x`, with noise of about 0.5."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=200)
    y = 10 + 0.5 * np.arange(200) + 3 * x + rng.normal(scale=0.5, size=200)
    return pd.DataFrame({"y": y, "x": x}, index=pd.date_range("2024-01-01", periods=200, name="date"))


@pytest.fixture
def fitted(monkeypatch):
    """A real ARIMA with a linear trend, fitted on the train split of `series`."""
    monkeypatch.setattr(train.mlflow, "log_artifact", MagicMock())
    data = series()
    model = ARIMA(data["y"].iloc[TRAIN], exog=data[["x"]].iloc[TRAIN], order=(1, 0, 0), trend="ct").fit()
    return data, model


def evaluate_test_split(data, model, folder):
    return train.evaluate_arima_model(
        model, data["y"].iloc[TRAIN], data["y"].iloc[TEST], "test", 1, str(folder),
        exog=data[["x"]].iloc[VAL.start:], y_val=data["y"].iloc[VAL],
    )


@pytest.mark.requires_mlflow
@pytest.mark.parametrize("input_features", [[], ["x"]], ids=["without exog", "with exog"])
def test_training_evaluates_each_split_on_its_own_dates(tmp_path, isolated_mlflow, monkeypatch, input_features):
    forecasts = {}

    def record(y_train, y_true, y_pred, model, prefix, experiment_dir, y_val=None):
        forecasts[prefix] = y_pred
        return {}

    monkeypatch.setattr(train, "generate_ts_plots", record)
    monkeypatch.setattr(mlflow.sklearn, "log_model", MagicMock())
    monkeypatch.setattr(train, "MlflowClient", MagicMock())
    data = series()
    data.to_csv(tmp_path / "series.csv")
    config = {
        "date_col_name": "date",
        "target_variable": "y",
        "input_features": input_features,
        "split_ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
        "hyperparameter_search_strategy": "manual",
        "manual_params": {"p": 1, "d": 1, "q": 0},
    }

    mlflow.set_experiment("arima-test-forecast")
    with mlflow.start_run():
        result = train.train_arima_model(str(tmp_path / "series.csv"), config, str(tmp_path / "experiment"))

    assert list(forecasts["val"].index) == list(data.index[VAL])
    assert list(forecasts["test"].index) == list(data.index[TEST])
    assert None not in {**result["val_metrics"], **result["test_metrics"]}.values()


def test_the_test_error_of_a_known_trend_is_only_its_noise(fitted, tmp_path):
    data, model = fitted

    metrics, _ = evaluate_test_split(data, model, tmp_path)

    # Compared with the validation dates, 30 days earlier, the error would be about 15.
    assert metrics["test_rmse"] < 2


def test_validation_metrics_use_the_forecast_that_follows_train(fitted, tmp_path):
    data, model = fitted
    y_val, exog_val = data["y"].iloc[VAL], data[["x"]].iloc[VAL]
    errors = y_val - model.forecast(steps=len(y_val), exog=exog_val)

    metrics, _ = train.evaluate_arima_model(
        model, data["y"].iloc[TRAIN], y_val, "val", 1, str(tmp_path), exog=exog_val,
    )

    assert metrics["val_rmse"] == pytest.approx(np.sqrt((errors ** 2).mean()))
    assert metrics["val_mae"] == pytest.approx(errors.abs().mean())


def test_all_the_plots_of_the_test_split_are_generated(fitted, tmp_path):
    data, model = fitted

    _, artifacts = evaluate_test_split(data, model, tmp_path)

    assert set(artifacts) == {"forecast_plot", "residuals_plot", "acf_pacf_plot"}
    assert None not in artifacts.values()
