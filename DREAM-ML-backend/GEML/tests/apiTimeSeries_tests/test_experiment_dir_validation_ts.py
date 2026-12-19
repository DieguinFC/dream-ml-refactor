"""Path validation in the time-series views that take experiment_dir (#132).

upload-and-clean-csv, generate-eda, encode-csv and train-model must refuse a
folder outside EXPERIMENTS_DIR with 400 before any service runs. A folder that
is inside but missing keeps the status each view had before (train-model
answers 404). The api views are covered in tests/api_tests.
"""

import json

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile

from apiTimeSeries import views

pytestmark = [pytest.mark.integration, pytest.mark.django_db]


def csv_file():
    return SimpleUploadedFile("data.csv", b"date,value\n2024-01-01,1\n", content_type="text/csv")


def upload(client, folder):
    return client.post("/api/ts/upload-and-clean-csv/", {"file": csv_file(), "experiment_dir": folder})


def generate_eda(client, folder):
    body = {"dataset_type": "eda", "experiment_dir": folder, "run_id": "r1"}
    return client.post("/api/ts/generate-eda/", data=json.dumps(body), content_type="application/json")


def encode(client, folder):
    return client.post(
        "/api/ts/encode-csv/",
        {
            "file": csv_file(),
            "experiment_dir": folder,
            "input_features": "value",
            "target_variables": "value",
            "run_id": "r1",
        },
    )


def train(client, folder):
    data = json.dumps({"experiment_dir": folder, "algorithm": "arima"})
    return client.post("/api/ts/train-model/", {"file": csv_file(), "data": data})


# Each view with the service that must not be reached.
SERVICES = {
    "upload-and-clean-csv": ("preProcessingService", "upload_and_clean_csv_logic"),
    "generate-eda": ("edaService", "generate_eda_logic"),
    "encode-csv": ("dataEncodingService", "encode_csv_logic"),
    "train-model": ("trainModelService", "train_model_logic"),
}
VIEWS = [
    pytest.param(upload, id="upload-and-clean-csv"),
    pytest.param(generate_eda, id="generate-eda"),
    pytest.param(encode, id="encode-csv"),
    pytest.param(train, id="train-model"),
]


@pytest.fixture
def base_dir(tmp_path, settings):
    base = tmp_path / "experimentos"
    base.mkdir()
    settings.EXPERIMENTS_DIR = str(base)
    return base


@pytest.fixture
def untouched(monkeypatch):
    """Make every service fail the test if a view reaches it."""

    def forbid(service, method):
        def fail(*args, **kwargs):
            pytest.fail(f"{method} ran with a folder that should have been refused")

        monkeypatch.setattr(getattr(views, service), method, fail)

    for service, method in SERVICES.values():
        forbid(service, method)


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


@pytest.mark.parametrize("call", VIEWS)
@pytest.mark.parametrize("kind", ["absolute", "dotdot", "sibling", "symlink"])
def test_a_folder_outside_the_base_answers_400(client, untouched, outside_dirs, call, kind):
    if kind not in outside_dirs:
        pytest.skip("symlinks need extra privileges on Windows, see #130")
    folder = outside_dirs[kind]

    response = call(client, folder)

    assert response.status_code == 400
    # The answer must not echo the requested path back.
    body = response.content.decode()
    assert folder not in body
    assert json.dumps(folder)[1:-1] not in body  # JSON escapes backslashes on Windows


@pytest.mark.parametrize("call", [v for v in VIEWS if v.id != "train-model"])
def test_a_missing_folder_inside_the_base_answers_400(client, untouched, base_dir, call):
    response = call(client, str(base_dir / "missing"))

    assert response.status_code == 400


def test_train_model_keeps_404_for_a_missing_folder_inside_the_base(client, untouched, base_dir):
    response = train(client, str(base_dir / "missing"))

    assert response.status_code == 404


def test_train_model_answers_400_outside_the_base_and_not_404(client, untouched, base_dir):
    response = train(client, str(base_dir.parent))

    assert response.status_code == 400
