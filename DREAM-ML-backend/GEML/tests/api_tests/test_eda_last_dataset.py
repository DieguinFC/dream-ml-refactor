"""The classification EDA describes the last processed dataset (#186).

The first report used to be returned again after cleaning other data, because the reports were
only generated when their files did not exist. Cleaning, Git, DVC and MLflow run for real. The
reports are replaced by fakes that write the data they receive, to check what they describe.
"""
import json
from pathlib import Path

import pandas as pd
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from reference_experiment import new_experiment

from api import services

pytestmark = [pytest.mark.integration, pytest.mark.requires_dvc, pytest.mark.requires_mlflow]

ORDERS = [("a.csv", "b.csv"), ("b.csv", "a.csv")]  # the order of the names must not matter


def dataset(start):
    return pd.DataFrame({"x": range(start, start + 20), "target": [i % 2 for i in range(20)]})


class DataReport:
    """Stands in for both report libraries and writes the data it receives."""

    def __init__(self, df, **kwargs):
        self.df = df

    def to_file(self, path):
        self.df.to_csv(path, index=False)

    def show_html(self, filepath, open_browser):
        self.to_file(filepath)


@pytest.fixture
def folder(tmp_path, settings, monkeypatch, isolated_mlflow):
    created = new_experiment(tmp_path / "experimentos", settings, monkeypatch, services)
    monkeypatch.setattr(services, "ProfileReport", DataReport)
    monkeypatch.setattr(services.sv, "analyze", DataReport)
    return created


def clean(folder, name, start):
    return services.upload_and_clean_csv_logic(
        csv_file=SimpleUploadedFile(name, dataset(start).to_csv(index=False).encode()),
        experiment_dir=folder,
        eliminar_duplicados=False,
        filtrar_outliers=False,
        relleno_valores_numericos="dejar",
        valor_imputacion=None,
    )


def assert_eda_describes(folder, dataset_type, processed_path):
    """Run the EDA and check the data of both reports and the recorded input."""
    result = services.generate_eda_logic(dataset_type, folder, "")

    expected = pd.read_csv(Path(folder, processed_path))
    for report in ("ydata_report_path", "sweetviz_report_path"):
        pd.testing.assert_frame_equal(pd.read_csv(Path(folder, result[report])), expected)
    step = json.loads(Path(folder, "pipeline_config.json").read_text())["steps"][-1]
    assert step["input_csv"] == Path(processed_path).as_posix()


@pytest.mark.parametrize("first, second", ORDERS)
def test_second_eda_describes_the_last_cleaned_file(folder, first, second):
    assert_eda_describes(folder, "eda", clean(folder, first, start=0)["processed_eda_path"])
    assert_eda_describes(folder, "eda", clean(folder, second, start=1000)["processed_eda_path"])


def test_second_eda_describes_new_data_with_the_same_name(folder):
    processed = clean(folder, "a.csv", start=0)["processed_eda_path"]
    assert_eda_describes(folder, "eda", processed)

    dataset(1000).to_csv(Path(folder, processed), index=False)

    assert_eda_describes(folder, "eda", processed)


@pytest.mark.parametrize("first, second", ORDERS)
def test_train_eda_describes_the_last_encoded_file(folder, first, second):
    clean(folder, "a.csv", start=0)
    config_path = Path(folder, "pipeline_config.json")
    config = json.loads(config_path.read_text())
    for name, start in ((first, 0), (second, 1000)):
        path = f"processed/processed_train_{name}"
        dataset(start).to_csv(Path(folder, path), index=False)
        config["steps"].append({"step": "data_encoding", "processed_train_path": path})
    config_path.write_text(json.dumps(config))

    assert_eda_describes(folder, "train", f"processed/processed_train_{second}")


def test_eda_that_cannot_generate_its_report_records_nothing(folder, monkeypatch):
    clean(folder, "a.csv", start=0)
    config_path = Path(folder, "pipeline_config.json")
    before = config_path.read_text()

    def fail(df, **kwargs):
        raise ValueError("cannot build the report")

    monkeypatch.setattr(services, "ProfileReport", fail)

    with pytest.raises(RuntimeError, match="ydata-profiling: cannot build the report"):
        services.generate_eda_logic("eda", folder, "")

    assert config_path.read_text() == before
