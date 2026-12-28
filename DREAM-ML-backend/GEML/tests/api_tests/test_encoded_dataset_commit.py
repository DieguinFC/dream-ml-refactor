"""The encoding step versions its output in Git and in the DVC remote (#170).

Git, DVC and MLflow run for real. Both apps are covered here because they share
`publish_encoded_dataset`.
"""
import shutil
import subprocess
from pathlib import Path

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile

from api import services
from apiTimeSeries.services import DataEncodingService

pytestmark = [pytest.mark.integration, pytest.mark.requires_mlflow, pytest.mark.requires_dvc]

ENCODED = "processed/processed_train_data.csv"
ENCODED_COMMIT = f"Add encoded data {ENCODED} with DVC"
CONFIG_COMMIT = "Update pipeline_config.json after data_encoding step"


def run(folder, *command):
    done = subprocess.run(command, cwd=folder, check=True, capture_output=True, text=True)
    return done.stdout


def subjects(folder):
    return run(folder, "git", "log", "--format=%s").splitlines()[::-1]


@pytest.fixture
def experiment(tmp_path, isolated_mlflow):
    """An experiment folder with Git, DVC, its remote and its MLflow experiment."""
    base = tmp_path / "experimentos"
    base.mkdir()
    folder = services.create_experiment_logic(str(base))["experiment_dir"]
    services.init_dvc_logic(folder)
    services.configure_dvc_remote_logic(folder)
    return folder


@pytest.fixture(params=["classification", "time series"])
def encode(request, experiment):
    """Encode a small dataset with the service of one app."""
    logic = {
        "classification": services.encode_csv_logic,
        "time series": DataEncodingService().encode_csv_logic,
    }[request.param]

    def call():
        return logic(
            csv_file=SimpleUploadedFile("data.csv", b"date,x,y\n2026-01-01,1,0\n2026-01-02,2,1\n"),
            experiment_dir=experiment,
            input_features=["x"],
            target_variables=["y"],
            apply_target_ohe=False,
            apply_target_label=False,
        )

    return call


def test_encoded_dataset_is_committed_before_the_config(experiment, encode):
    result = encode()

    assert set(result) == {"status", "processed_train_path", "run_id"}
    assert result["processed_train_path"] == ENCODED
    tracked = run(experiment, "git", "ls-files", "processed").splitlines()
    assert sorted(tracked) == ["processed/.gitignore", f"{ENCODED}.dvc"]
    assert run(experiment, "git", "status", "--porcelain", "processed") == ""
    assert subjects(experiment)[-2:] == [ENCODED_COMMIT, CONFIG_COMMIT]


def test_encoded_dataset_can_be_restored_from_the_remote(experiment, encode):
    encode()
    dataset = Path(experiment, ENCODED)
    content = dataset.read_bytes()
    dataset.unlink()
    shutil.rmtree(Path(experiment, ".dvc_cache"))

    run(experiment, "dvc", "pull", ENCODED)

    assert dataset.read_bytes() == content


def test_encoding_the_same_data_twice_adds_no_second_data_commit(experiment, encode):
    encode()
    encode()

    log = subjects(experiment)
    assert log.count(ENCODED_COMMIT) == 1
    assert log.count(CONFIG_COMMIT) == 2


@pytest.mark.parametrize(
    "failing, message",
    [
        ("git", "Error al comitear el archivo codificado"),
        ("dvc", "Error al subir el archivo codificado"),
    ],
)
def test_a_failed_command_is_reported(monkeypatch, tmp_path, failing, message):
    def fake_run(command, **kwargs):
        if command[0] == failing:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(services.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match=message):
        services.publish_encoded_dataset(str(tmp_path), ENCODED)
