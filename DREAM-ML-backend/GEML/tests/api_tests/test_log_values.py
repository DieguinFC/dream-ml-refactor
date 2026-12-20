"""Request values in the logs (#135, #136).

A value that comes from a request must not be able to add lines to the log. The
folder and the file name are cleaned where they are validated (`resolve_experiment_dir`
and `upload_file_name`); the few values that are only logged go through `log_value`.
The messages stay the same for any value without a line break.
"""

import pandas as pd
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile

from api import views
from api.log_utils import log_value
from api.paths import ExperimentPathError, resolve_experiment_dir
from api.train import load_and_validate_data
from api import train as api_train
from apiTimeSeries import train as ts_train
from apiTimeSeries import views as ts_views


@pytest.mark.unit
@pytest.mark.parametrize(
    "value, expected",
    [
        ("plain", "plain"),
        ("with spaces and ñ", "with spaces and ñ"),
        ("a\nb", "ab"),
        ("a\r\nb", "ab"),
        ("a\rb\n", "ab"),
        ("\n\n", ""),
        ("a\x0bb\x0cc\x85d\u2028e\u2029f\x1bg", "abcdefg"),
        (None, "None"),
        (7, "7"),
        (["a", "b"], "['a', 'b']"),
    ],
)
def test_log_value_removes_line_breaks_and_keeps_the_rest(value, expected):
    assert log_value(value) == expected


@pytest.mark.unit
@pytest.mark.parametrize("suffix", ["\nforged line", "\r\nforged", "\x0bforged", "\x85forged"])
def test_a_folder_with_control_characters_is_refused_without_repeating_it(tmp_path, settings, suffix):
    base = tmp_path / "experimentos"
    base.mkdir()
    settings.EXPERIMENTS_DIR = str(base)

    with pytest.raises(ExperimentPathError) as error:
        resolve_experiment_dir(str(base) + suffix)

    assert str(error.value) == "Ruta de experimento vacía o inválida"


@pytest.mark.unit
def test_a_valid_folder_is_returned_as_it_was(tmp_path, settings):
    base = tmp_path / "experimentos"
    folder = base / "Exp_1"
    folder.mkdir(parents=True)
    settings.EXPERIMENTS_DIR = str(base)

    assert resolve_experiment_dir(str(folder)) == str(folder.resolve())


def record(monkeypatch, logger, method):
    """Replace one logger method with a function that keeps the messages."""
    messages = []
    monkeypatch.setattr(logger, method, lambda message, *args, **kwargs: messages.append(message))
    return messages


@pytest.fixture
def folder(tmp_path, settings):
    base = tmp_path / "experimentos"
    experiment = base / "Exp_1"
    experiment.mkdir(parents=True)
    settings.EXPERIMENTS_DIR = str(base)
    return experiment


def encode_fields(folder, **extra):
    csv = SimpleUploadedFile("data.csv", b"a,b\n1,2\n", content_type="text/csv")
    return {"file": csv, "experiment_dir": str(folder), "input_features": "a", "target_variables": "b", **extra}


@pytest.mark.django_db
@pytest.mark.integration
@pytest.mark.parametrize(
    "url, module",
    [("/api/encode-csv/", views), ("/api/ts/encode-csv/", ts_views)],
    ids=["api", "time-series"],
)
def test_encode_csv_logs_a_run_id_without_line_breaks(client, monkeypatch, folder, url, module):
    monkeypatch.setattr(module.mlflow, "get_run", lambda run_id: None)
    messages = record(monkeypatch, module.logger, "error")

    response = client.post(url, encode_fields(folder, run_id="r1\nforged line"))

    assert response.status_code == 400
    assert "Run padre no encontrado o no activo: r1forged line" in messages


@pytest.mark.django_db
@pytest.mark.integration
def test_ts_encode_csv_logs_an_invalid_lag_option_without_line_breaks(client, monkeypatch, folder):
    messages = record(monkeypatch, ts_views.logger, "error")

    response = client.post("/api/ts/encode-csv/", encode_fields(folder, run_id="r1", lag_nan_handling="bad\nvalue"))

    assert response.status_code == 400
    assert "Invalid lag_nan_handling: badvalue" in messages


@pytest.mark.unit
def test_a_column_name_with_a_line_break_is_logged_on_one_line(tmp_path, monkeypatch):
    path = tmp_path / "data.csv"
    pd.DataFrame({"x\ny": [1.0, None], "target": [0, 1]}).to_csv(path, index=False)
    messages = record(monkeypatch, api_train.logger, "warning")

    load_and_validate_data(str(path), ["x\ny"], "target")

    assert messages == ["Columna xy contiene valores nulos"]


@pytest.mark.unit
def test_a_time_series_target_name_with_a_line_break_is_logged_on_one_line(tmp_path, monkeypatch):
    path = tmp_path / "series.csv"
    pd.DataFrame({"date": ["2024-01-01", "2024-01-02", "2024-01-03"], "y\nz": [1.0, None, 3.0]}).to_csv(path, index=False)
    messages = record(monkeypatch, ts_train.logger, "warning")

    ts_train.load_and_validate_ts_data(str(path), "date", "y\nz")

    assert messages == ["La serie objetivo yz contiene valores nulos"]
