"""Encoding refuses "drop" when it leaves gaps in the dates (#169).

Training needs a series with a regular frequency. The endpoint tests use the real
service, with Git, DVC and MLflow running for real.
"""
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from mlflow.tracking import MlflowClient

from api import services as api_services
from apiTimeSeries.data_encoding_utils import dropping_nans_breaks_frequency
from apiTimeSeries.train import load_and_validate_ts_data

pytestmark = [pytest.mark.integration, pytest.mark.django_db]

ENCODED = "processed/processed_train_series.csv"


def series(days=10, missing=()):
    """A daily series whose feature `x` is empty in the given positions."""
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=days).strftime("%Y-%m-%d"),
        "x": [None if i in missing else float(i) for i in range(days)],
        "y": [float(i * 2) for i in range(days)],
    })


@pytest.mark.parametrize(
    "df, lags, expected",
    [
        (series(), 2, False),
        (series(missing=[0]), 2, False),
        (series(missing=[9]), 2, False),
        (series(missing=[5]), 1, True),
        (series(days=4), 2, True),
        (series(missing=[5]).drop(index=[2, 6]), 1, False),
        (series(missing=[5]).assign(date="not a date"), 1, False),
    ],
    ids=["only-lag-rows", "missing-first", "missing-last", "missing-middle", "too-few-rows",
         "irregular-before", "unreadable-dates"],
)
def test_detects_when_dropping_rows_breaks_the_frequency(df, lags, expected):
    assert dropping_nans_breaks_frequency(df, ["x"], lags) is expected


def test_dates_with_different_utc_offsets_are_not_judged():
    df = series(missing=[5])
    df["date"] += ["T00:00:00+01:00"] * 4 + ["T00:00:00+02:00"] * 6

    assert dropping_nans_breaks_frequency(df, ["x"], 1) is False


def test_uses_the_given_date_column_and_the_rows_in_any_order():
    df = series(missing=[5])[["y", "x", "date"]].iloc[::-1].reset_index(drop=True)

    assert dropping_nans_breaks_frequency(df, ["x"], 1, "date") is True
    assert dropping_nans_breaks_frequency(df, ["x"], 1, "no such column") is False


@pytest.fixture
def experiment(tmp_path, settings, monkeypatch, isolated_mlflow):
    """An experiment folder with Git, DVC and its remote, in the store of `isolated_mlflow`."""
    settings.EXPERIMENTS_DIR = str(tmp_path)
    monkeypatch.setenv("EXPERIMENTS_DIR", str(tmp_path))
    folder = api_services.create_experiment_logic(str(tmp_path))["experiment_dir"]
    api_services.init_dvc_logic(folder)
    api_services.configure_dvc_remote_logic(folder)
    return Path(folder)


@pytest.fixture
def encode(client, experiment):
    """Post a series to encode-csv, with one lag, and return the response."""
    parent = MlflowClient().create_run(
        mlflow.get_experiment_by_name(experiment.name).experiment_id
    ).info.run_id

    def call(df, nan_handling):
        return client.post("/api/ts/encode-csv/", {
            "file": SimpleUploadedFile("series.csv", df.to_csv(index=False).encode()),
            "experiment_dir": str(experiment),
            "input_features": "x",
            "target_variables": "y",
            "run_id": parent,
            "lag_periods": "1",
            "lag_nan_handling": nan_handling,
            "date_column": "date",
        })

    return call


def run_count(experiment):
    client = MlflowClient()
    return len(client.search_runs([client.get_experiment_by_name(experiment.name).experiment_id]))


@pytest.mark.requires_mlflow
@pytest.mark.requires_dvc
def test_drop_with_a_missing_value_in_the_middle_answers_400_and_can_be_retried(experiment, encode):
    df = series(missing=[5])
    runs = run_count(experiment)
    config = (experiment / "pipeline_config.json").read_text()

    response = encode(df, "drop")

    assert response.status_code == 400
    assert set(response.json()) == {"status"}
    assert "Eliminar filas con NaN deja huecos en las fechas" in response.json()["status"]
    assert run_count(experiment) == runs
    assert not (experiment / ENCODED).exists()
    assert (experiment / "pipeline_config.json").read_text() == config

    assert encode(df, "forward_fill").status_code == 200
    assert (experiment / ENCODED).exists()


@pytest.mark.requires_mlflow
@pytest.mark.requires_dvc
def test_a_corrected_file_with_the_same_name_replaces_the_refused_one(experiment, encode):
    assert encode(series(missing=[5]), "drop").status_code == 400

    assert encode(series(), "drop").status_code == 200
    assert len(pd.read_csv(experiment / ENCODED)) == 9


@pytest.mark.requires_mlflow
@pytest.mark.requires_dvc
def test_a_refusal_keeps_a_file_that_was_already_in_the_experiment(experiment, encode):
    existing = experiment / "raw" / "series.csv"
    existing.parent.mkdir(exist_ok=True)
    existing.write_text(series(missing=[5]).to_csv(index=False))

    assert encode(series(missing=[5]), "drop").status_code == 400
    assert existing.exists()


@pytest.mark.requires_mlflow
@pytest.mark.requires_dvc
def test_drop_without_gaps_gives_the_same_output_as_before(experiment, encode):
    df = series()

    response = encode(df, "drop")

    assert response.status_code == 200
    expected = df.assign(x_lag_1=df["x"].shift(1)).iloc[1:].reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.read_csv(experiment / ENCODED), expected)
    assert len(load_and_validate_ts_data(str(experiment / ENCODED), "date", "y")) == 9


@pytest.mark.requires_mlflow
@pytest.mark.requires_dvc
def test_leave_as_is_still_accepts_a_missing_value_in_the_middle(experiment, encode):
    assert encode(series(missing=[5]), "leave_as_is").status_code == 200
    assert len(pd.read_csv(experiment / ENCODED)) == 10
