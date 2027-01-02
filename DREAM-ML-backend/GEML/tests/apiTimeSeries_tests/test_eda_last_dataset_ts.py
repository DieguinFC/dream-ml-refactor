"""The time-series EDA describes the last cleaned dataset (#186).

Same checks as tests/api_tests/test_eda_last_dataset.py. Cleaning, Git, DVC and MLflow run for
real. The report is replaced by a fake that writes the data it receives.
"""
import json
from pathlib import Path

import pandas as pd
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from reference_experiment import new_experiment

from apiTimeSeries import services

pytestmark = [pytest.mark.integration, pytest.mark.requires_dvc, pytest.mark.requires_mlflow]


def series(start):
    days = pd.date_range("2026-01-01", periods=20)
    return pd.DataFrame({"date": [day.date().isoformat() for day in days], "y": range(start, start + 20)})


class DataReport:
    """Stands in for ydata-profiling and writes the data it receives."""

    def __init__(self, df, **kwargs):
        self.df = df

    def to_file(self, path):
        self.df.to_csv(path, index=False)


@pytest.fixture
def folder(tmp_path, settings, monkeypatch, isolated_mlflow):
    created = new_experiment(tmp_path / "experimentos", settings, monkeypatch, services)
    monkeypatch.setattr(services, "ProfileReport", DataReport)
    return created


def clean(folder, name, start):
    return services.PreProcessingService().upload_and_clean_csv_logic(
        csv_file=SimpleUploadedFile(name, series(start).to_csv(index=False).encode()),
        experiment_dir=folder,
        optional_methods=[],
    )["processed_eda_path"]


def assert_eda_describes(folder, processed_path):
    """Run the EDA and check the data of the report and the recorded input."""
    result = services.EdaService().generate_eda_logic("eda", folder, "")

    expected = pd.read_csv(Path(folder, processed_path))
    pd.testing.assert_frame_equal(pd.read_csv(Path(folder, result["ydata_report_path"])), expected)
    step = json.loads(Path(folder, "pipeline_config.json").read_text())["steps"][-1]
    assert step["input_csv"] == Path(processed_path).as_posix()


# The order of the names must not matter.
@pytest.mark.parametrize("first, second", [("a.csv", "b.csv"), ("b.csv", "a.csv")])
def test_second_eda_describes_the_last_cleaned_file(folder, first, second):
    assert_eda_describes(folder, clean(folder, first, start=0))
    assert_eda_describes(folder, clean(folder, second, start=1000))


def test_second_eda_describes_new_data_with_the_same_name(folder):
    processed = clean(folder, "a.csv", start=0)
    assert_eda_describes(folder, processed)

    series(1000).to_csv(Path(folder, processed), index=False)

    assert_eda_describes(folder, processed)
