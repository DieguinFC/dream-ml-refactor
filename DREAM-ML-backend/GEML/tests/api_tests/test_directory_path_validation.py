"""Path validation for ``directory_path`` in the api views (#133).

create-experiment, start-mlflow and get-experiment-summary must refuse a folder
outside EXPERIMENTS_DIR with 400 before any logic runs. start-mlflow and
create-experiment still accept EXPERIMENTS_DIR itself. get-pipeline-config is
covered in test_paths.py.
"""

import os

import pytest

from api import views

from .test_contracts_setup_read import get, post
from .test_experiment_dir_validation import base_dir, outside_dirs  # noqa: F401 (fixtures)

pytestmark = [pytest.mark.integration, pytest.mark.django_db]

KINDS = ["absolute", "dotdot", "sibling", "symlink"]


def start_mlflow(client, folder):
    return post(client, "start-mlflow", {"directory_path": folder})


def create_experiment(client, folder):
    return post(client, "create-experiment", {"directory_path": folder})


def summary(client, folder):
    return get(client, "get-experiment-summary", directory_path=folder)


# Each view with the name of the function it must not reach.
VIEWS = [
    pytest.param(start_mlflow, "start_mlflow_logic", id="start-mlflow"),
    pytest.param(create_experiment, "create_experiment_logic", id="create-experiment"),
    pytest.param(summary, "generate_experiment_summary_pdf", id="get-experiment-summary"),
]


@pytest.fixture
def untouched(monkeypatch):
    """Make every function behind these views fail the test if it is reached."""

    def forbid(name):
        def fail(*args, **kwargs):
            pytest.fail(f"{name} ran with a folder that should have been refused")

        monkeypatch.setattr(views, name, fail)

    for param in VIEWS:
        forbid(param.values[1])


@pytest.mark.parametrize("call, target", VIEWS)
@pytest.mark.parametrize("kind", KINDS)
def test_a_folder_outside_the_base_answers_400(client, untouched, outside_dirs, call, target, kind):  # noqa: F811
    if kind not in outside_dirs:
        pytest.skip("symlinks need extra privileges on Windows, see #130")
    folder = outside_dirs[kind]

    response = call(client, folder)

    assert response.status_code == 400
    # The answer must not echo the requested path back.
    body = response.content.decode()
    assert folder not in body
    assert folder.replace("\\", "\\\\") not in body  # JSON escapes backslashes on Windows


@pytest.mark.parametrize("call, target", VIEWS)
def test_a_missing_folder_inside_the_base_answers_400(client, untouched, base_dir, call, target):  # noqa: F811
    response = call(client, str(base_dir / "missing"))

    assert response.status_code == 400


@pytest.mark.parametrize("call", [start_mlflow, create_experiment])
def test_the_base_folder_itself_is_accepted(client, base_dir, monkeypatch, call):  # noqa: F811
    seen = []

    def record(folder):
        seen.append(folder)
        return {"status": "ok", "experiment_name": "Exp_1"}

    monkeypatch.setattr(views, "start_mlflow_logic", record)
    monkeypatch.setattr(views, "create_experiment_logic", record)

    response = call(client, str(base_dir))

    assert response.status_code in (200, 201)
    assert seen == [os.path.realpath(base_dir)]


def test_create_experiment_without_a_folder_uses_the_configured_base(client, base_dir, monkeypatch):  # noqa: F811
    seen = []

    def record(folder):
        seen.append(folder)
        return {"experiment_name": "Exp_1"}

    monkeypatch.setattr(views, "create_experiment_logic", record)

    response = post(client, "create-experiment")

    assert response.status_code == 201
    assert seen == [str(base_dir)]
