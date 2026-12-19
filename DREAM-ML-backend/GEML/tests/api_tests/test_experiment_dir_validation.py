"""Path validation in the api views that take experiment_dir (#131).

configure-dvc-remote, upload-and-clean-csv, generate-eda, encode-csv,
start-jupyter and train-model must refuse a folder outside EXPERIMENTS_DIR with
400 before any logic runs. A folder that is inside but missing keeps the status
each view had before (train-model answers 404). init-dvc and get-pipeline-config
are covered in test_paths.py.
"""

import json

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile

from api import views

from .test_contracts_setup_read import post

pytestmark = [pytest.mark.integration, pytest.mark.django_db]


def csv_file():
    return SimpleUploadedFile("data.csv", b"a,b\n1,2\n", content_type="text/csv")


def configure_remote(client, folder):
    return post(client, "configure-dvc-remote", {"experiment_dir": folder})


def upload(client, folder):
    return client.post("/api/upload-and-clean-csv/", {"file": csv_file(), "experiment_dir": folder})


def generate_eda(client, folder):
    return post(client, "generate-eda", {"dataset_type": "eda", "experiment_dir": folder, "run_id": "r1"})


def encode(client, folder):
    return client.post(
        "/api/encode-csv/",
        {
            "file": csv_file(),
            "experiment_dir": folder,
            "input_features": "a",
            "target_variables": "b",
            "run_id": "r1",
        },
    )


def start_jupyter(client, folder):
    return post(client, "start-jupyter", {"experiment_dir": folder, "run_id": "r1"})


def train(client, folder):
    data = json.dumps({"experiment_dir": folder, "algorithm": "logistic_regression"})
    return client.post("/api/train-model/", {"file": csv_file(), "data": data})


# Each view with the name of the logic function it must not reach.
VIEWS = [
    pytest.param(configure_remote, "configure_dvc_remote_logic", id="configure-dvc-remote"),
    pytest.param(upload, "upload_and_clean_csv_logic", id="upload-and-clean-csv"),
    pytest.param(generate_eda, "generate_eda_logic", id="generate-eda"),
    pytest.param(encode, "encode_csv_logic", id="encode-csv"),
    pytest.param(start_jupyter, "start_jupyter_logic", id="start-jupyter"),
    pytest.param(train, "train_model_logic", id="train-model"),
]


@pytest.fixture
def base_dir(tmp_path, settings):
    base = tmp_path / "experimentos"
    base.mkdir()
    settings.EXPERIMENTS_DIR = str(base)
    return base


LOGIC_FUNCTIONS = [
    "configure_dvc_remote_logic",
    "upload_and_clean_csv_logic",
    "generate_eda_logic",
    "encode_csv_logic",
    "start_jupyter_logic",
    "train_model_logic",
]


@pytest.fixture
def untouched(monkeypatch):
    """Make every logic function fail the test if a view reaches it."""

    def forbid(name):
        def fail(*args, **kwargs):
            pytest.fail(f"{name} ran with a folder that should have been refused")

        monkeypatch.setattr(views, name, fail)

    for name in LOGIC_FUNCTIONS:
        forbid(name)


@pytest.fixture
def outside_dirs(base_dir):
    outside = base_dir.parent / "outside"
    outside.mkdir()
    folders = {
        "absolute": str(outside),
        "dotdot": str(base_dir / ".." / "outside"),
        "sibling": str(base_dir) + "-2",
    }
    link = base_dir / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
        folders["symlink"] = str(link)
    except OSError:  # creating symlinks needs extra privileges on Windows
        pass
    return folders


@pytest.mark.parametrize("call, logic", VIEWS)
@pytest.mark.parametrize("kind", ["absolute", "dotdot", "sibling", "symlink"])
def test_a_folder_outside_the_base_answers_400(client, untouched, outside_dirs, call, logic, kind):
    if kind not in outside_dirs:
        pytest.skip("symlinks need extra privileges on Windows, see #130")
    folder = outside_dirs[kind]

    response = call(client, folder)

    assert response.status_code == 400
    # The answer must not echo the requested path back.
    body = response.content.decode()
    assert folder not in body
    assert json.dumps(folder)[1:-1] not in body  # JSON escapes backslashes on Windows


@pytest.mark.parametrize("call, logic", [v for v in VIEWS if v.id != "train-model"])
def test_a_missing_folder_inside_the_base_answers_400(client, untouched, base_dir, call, logic):
    response = call(client, str(base_dir / "missing"))

    assert response.status_code == 400


def test_train_model_keeps_404_for_a_missing_folder_inside_the_base(client, untouched, base_dir):
    response = train(client, str(base_dir / "missing"))

    assert response.status_code == 404


def test_train_model_answers_400_outside_the_base_and_not_404(client, untouched, base_dir):
    response = train(client, str(base_dir.parent))

    assert response.status_code == 400
