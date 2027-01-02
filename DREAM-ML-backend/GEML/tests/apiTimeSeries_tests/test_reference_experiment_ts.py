"""A time-series experiment records the same as the stored reference (#182).

It runs every step through the functions the endpoints call, with real Git, DVC and MLflow,
and trains XGBoost in manual mode. See `reference_experiment.py` for what is compared. When a
fix changes what is recorded on purpose, update the stored file in the same PR; do not update
it to make a refactor pass.
"""
import json
from pathlib import Path

import pandas as pd
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from reference_experiment import assert_matches, new_experiment, summarize, uploaded

from apiTimeSeries import services

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.requires_dvc,
              pytest.mark.requires_mlflow]

REFERENCE = Path(__file__).parent / "data" / "reference_experiment.json"


def series_csv():
    """80 consecutive days, so that a daily frequency can be inferred."""
    return pd.DataFrame({
        "date": [day.date().isoformat() for day in pd.date_range("2026-01-01", periods=80)],
        "x1": [round((i % 7) * 0.5, 2) for i in range(80)],
        "y": [round(10 + i * 0.3 + (i % 5), 2) for i in range(80)],
    }).to_csv(index=False).encode()


def test_experiment_matches_the_reference(tmp_path, settings, monkeypatch, isolated_mlflow, record_property):
    folder = new_experiment(tmp_path / "experimentos", settings, monkeypatch, services)
    cleaned = services.PreProcessingService().upload_and_clean_csv_logic(
        csv_file=SimpleUploadedFile("series.csv", series_csv()),
        experiment_dir=folder,
        optional_methods=[],
    )
    services.EdaService().generate_eda_logic("eda", folder, cleaned["run_id"])
    encoded = services.DataEncodingService().encode_csv_logic(
        csv_file=uploaded(folder, cleaned["processed_eda_path"]),
        experiment_dir=folder,
        input_features=["x1"],
        target_variables=["y"],
        apply_target_ohe=False,
        apply_target_label=False,
        lag_periods=1,
        lag_nan_handling="drop",
        date_column="date",
    )
    columns = pd.read_csv(Path(folder, encoded["processed_train_path"])).columns
    services.TrainModelService().train_model_logic(uploaded(folder, encoded["processed_train_path"]), {
        "experiment_dir": folder,
        "algorithm": "xgboost",
        "model_name": "ReferenceModel",
        "date_col_name": "date",
        "target_variable": "y",
        "input_features": [column for column in columns if column not in ("date", "y")],
        "forecast_horizon": 1,
        "hyperparameter_search_strategy": "manual",
        "manual_params": {"n_estimators": 5, "max_depth": 2, "learning_rate": 0.1},
    })

    obtained = summarize(folder)

    record_property("summary", json.dumps(obtained))
    assert_matches(REFERENCE, obtained)
