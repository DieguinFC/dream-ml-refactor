"""An experiment trained with PatchTSMixer keeps its steps and can be replayed (#199).

Git, DVC and MLflow run for real, and the model is very small. The options are different from
the defaults, so a replay that ignores them records other values.
"""
import json
from pathlib import Path

import pandas as pd
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from reference_experiment import new_experiment, uploaded

from api.utils import generate_experiment_summary_pdf
from apiTimeSeries import services
from apiTimeSeries.train import train_patchtsmixer_model

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.requires_dvc,
              pytest.mark.requires_mlflow]

OPTIONS = {
    "date_col_name": "date",
    "patchtsmixer_channels": ["y", "x1"],
    "forecast_horizon": 4,
    "split_ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
    "manual_params": {
        "context_length": 32, "patch_length": 16, "d_model": 8, "num_layers": 1, "dropout": 0.1,
        "learning_rate": 0.01, "batch_size": 16, "epochs": 1, "early_stopping_patience": 1,
        # An advanced option that changes the size of the model.
        "mode": "mix_channel",
    },
}


def series_csv():
    """120 consecutive days, so that a daily frequency can be inferred."""
    return pd.DataFrame({
        "date": [day.date().isoformat() for day in pd.date_range("2026-01-01", periods=120)],
        "x1": [round((i % 7) * 0.5, 2) for i in range(120)],
        "y": [round(10 + i * 0.3 + (i % 5), 2) for i in range(120)],
    }).to_csv(index=False).encode()


def read_config(folder):
    return json.loads(Path(folder, "pipeline_config.json").read_text(encoding="utf-8"))


@pytest.fixture
def trained(tmp_path, settings, monkeypatch, isolated_mlflow):
    """The folder of a trained experiment, and its config just before the training."""
    folder = new_experiment(tmp_path / "experimentos", settings, monkeypatch, services)
    cleaned = services.PreProcessingService().upload_and_clean_csv_logic(
        csv_file=SimpleUploadedFile("series.csv", series_csv()), experiment_dir=folder, optional_methods=[],
    )
    before = read_config(folder)
    services.TrainModelService().train_model_logic(
        uploaded(folder, cleaned["processed_eda_path"]),
        {"experiment_dir": folder, "algorithm": "patchtsmixer", **OPTIONS},
    )
    return folder, before


def test_training_adds_a_step_and_keeps_the_rest(trained, tmp_path):
    folder, before = trained

    config = read_config(folder)

    assert {**config, "steps": config["steps"][:-1]} == before
    step = config["steps"][-1]
    assert step["step"] == "train_patchtsmixer"
    assert step["algorithm"] == "patchtsmixer"
    assert step["hyperparameters"] == OPTIONS["manual_params"]
    assert {key: step[key] for key in OPTIONS if key != "manual_params"} == {
        key: value for key, value in OPTIONS.items() if key != "manual_params"
    }
    summary = tmp_path / "summary.pdf"
    generate_experiment_summary_pdf(str(Path(folder, "pipeline_config.json")), str(summary))
    assert summary.stat().st_size > 0


def test_replay_trains_with_the_recorded_options(trained):
    folder, _ = trained
    config = read_config(folder)

    result = services.PipelineService().run_pipeline_logic({"pipeline_config": config})

    original = read_config(folder)["steps"][-1]
    replayed = read_config(result["experiment_dir"])["steps"][-1]
    # Each experiment has its own copy of the dataset.
    for step in (original, replayed):
        del step["data_params"]["dataset_path"]
    for key in ("data_params", "model_params", "training_params", "hyperparameters"):
        assert replayed[key] == original[key], key


def test_an_experiment_that_lost_its_steps_can_be_trained_again(tmp_path, isolated_mlflow):
    """Before #199 the training replaced the config with one that had no steps."""
    dataset = tmp_path / "series.csv"
    dataset.write_bytes(series_csv())
    folder = tmp_path / "experiment"
    folder.mkdir()
    Path(folder, "pipeline_config.json").write_text('{"model_type": "PatchTSMixer"}')

    train_patchtsmixer_model(str(dataset), OPTIONS, str(folder))

    config = read_config(folder)
    assert [step["step"] for step in config["steps"]] == ["train_patchtsmixer"]
    assert config["model_type"] == "PatchTSMixer"
