"""Names of uploaded files that reach `dvc` and `git` (#134).

upload-and-clean-csv and encode-csv, in both apps, build file paths from the name the
client sends and pass them to `dvc add`, `git add`, `git commit` and `dvc push`. A name
that is empty, is "." or "..", starts with "-" or has control characters is refused with
a ValueError (the views answer 400) before any folder is created or command runs.
Spaces and accents stay valid. Folder parts of the name are still dropped, as before.
"""

from types import SimpleNamespace

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile

from api import services
from api.paths import InvalidFileNameError, upload_file_name
from apiTimeSeries import services as ts_services
from apiTimeSeries.services import DataEncodingService, PreProcessingService

pytestmark = pytest.mark.unit

BAD_NAMES = [
    "-rf.csv",
    "--help",
    "-",
    "",
    ".",
    "..",
    "a\nb.csv",
    "a\tb.csv",
    "a\x00b.csv",
    "a\x7fb.csv",
    "a\x85b.csv",
    "dir/-rf.csv",
    "dir/..",
    None,
    7,
]


@pytest.mark.parametrize(
    "name, expected",
    [
        ("data.csv", "data.csv"),
        ("ventas de enero.csv", "ventas de enero.csv"),
        ("año 2026 ñandú.csv", "año 2026 ñandú.csv"),
        ("data-2026.csv", "data-2026.csv"),
        ("a-b_c (1).csv", "a-b_c (1).csv"),
        ("ñandú, café & té.csv", "ñandú, café & té.csv"),
        ("日本語のデータ.csv", "日本語のデータ.csv"),
        ("x" * 200 + ".csv", "x" * 200 + ".csv"),
        ("dir/sub dir/ventas 2026.csv", "ventas 2026.csv"),
        ("..data.csv", "..data.csv"),
        ("folder/data.csv", "data.csv"),
        ("/tmp/x/../../etc/passwd.csv", "passwd.csv"),
    ],
)
def test_a_printable_name_is_kept_and_the_folder_part_is_dropped(name, expected):
    assert upload_file_name(name) == expected


@pytest.mark.parametrize("name", BAD_NAMES)
def test_an_unsafe_name_is_refused_without_repeating_it(name):
    with pytest.raises(InvalidFileNameError) as error:
        upload_file_name(name)

    assert isinstance(error.value, ValueError)  # the views turn ValueError into 400
    assert str(error.value) == "El nombre del archivo no es válido"  # never the name itself


def fake_upload(name):
    return SimpleNamespace(name=name, chunks=lambda: [b"a,b\n1,2\n"])


CALLS = [
    pytest.param(
        lambda file, folder: services.upload_and_clean_csv_logic(file, folder, False, False, "dejar", None),
        id="api-upload",
    ),
    pytest.param(
        lambda file, folder: services.encode_csv_logic(file, folder, ["a"], ["b"], False, False),
        id="api-encode",
    ),
    pytest.param(
        lambda file, folder: PreProcessingService().upload_and_clean_csv_logic(file, folder, []),
        id="ts-upload",
    ),
    pytest.param(
        lambda file, folder: DataEncodingService().encode_csv_logic(file, folder, ["a"], ["b"], False, False),
        id="ts-encode",
    ),
]


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("name", ["-rf.csv", "a\nb.csv", ".."])
def test_a_refused_name_stops_before_any_folder_or_command(call, name, tmp_path, monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("a command ran for a file name that should have been refused")

    # Both services use the same `subprocess` module.
    monkeypatch.setattr(services.subprocess, "run", forbid)
    monkeypatch.setattr(ts_services.subprocess, "run", forbid)

    with pytest.raises(InvalidFileNameError):
        call(fake_upload(name), str(tmp_path))

    assert list(tmp_path.iterdir()) == []


@pytest.mark.django_db
@pytest.mark.parametrize("url", ["/api/upload-and-clean-csv/", "/api/ts/upload-and-clean-csv/"])
def test_the_upload_views_answer_400_for_a_refused_name(client, settings, tmp_path, url):
    base = tmp_path / "experimentos"
    folder = base / "Exp_1"
    folder.mkdir(parents=True)
    settings.EXPERIMENTS_DIR = str(base)
    upload = SimpleUploadedFile("-rf.csv", b"a,b\n1,2\n", content_type="text/csv")

    response = client.post(url, {"file": upload, "experiment_dir": str(folder)})

    assert response.status_code == 400
    assert response.json() == {"status": "Valor inválido: El nombre del archivo no es válido"}
    assert list(folder.iterdir()) == []  # no raw/ or processed/ folder was created
