"""How the API starts MLflow and Jupyter (#138).

MLflow listens on 127.0.0.1 unless MLFLOW_HOST says otherwise (the container sets
0.0.0.0, and docker-compose publishes the port on 127.0.0.1 only). Jupyter listens on
127.0.0.1 and keeps Tornado's XSRF check on. The Jupyter port must be an integer
between 1024 and 65535.
"""

import contextlib
import json
import types

import pytest

from api import utils, views


class FakeProcess:
    pid = 4321

    def poll(self):
        return None

    def terminate(self):
        pass


@pytest.fixture
def popen(monkeypatch):
    """Replace subprocess.Popen in api.utils and keep the commands it was given."""
    commands = []

    def fake(command, **kwargs):
        commands.append(command)
        return FakeProcess()

    monkeypatch.setattr(utils.subprocess, "Popen", fake)
    return commands


def value_after(command, flag):
    return command[command.index(flag) + 1]


@pytest.mark.unit
@pytest.mark.parametrize(
    "environment, host",
    [(None, "127.0.0.1"), ("0.0.0.0", "0.0.0.0"), ("192.168.1.5", "192.168.1.5")],
)
def test_mlflow_listens_on_loopback_unless_the_environment_says_otherwise(
    tmp_path, monkeypatch, popen, environment, host
):
    if environment is None:
        monkeypatch.delenv("MLFLOW_HOST", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_HOST", environment)
    monkeypatch.setattr(utils, "mlflow_process", None)
    monkeypatch.setattr(utils, "is_mlflow_running", lambda url: True)

    result = utils.start_mlflow_logic(str(tmp_path))

    assert result["status"] == "Servidor MLflow iniciado exitosamente"
    assert value_after(popen[0], "--host") == host
    assert value_after(popen[0], "--port") == "5000"


@pytest.fixture
def jupyter_environment(tmp_path, monkeypatch):
    """Everything start_jupyter_logic needs besides the process itself."""
    folder = tmp_path / "Exp_1"
    folder.mkdir()
    monkeypatch.setattr(utils, "is_port_available", lambda port: True)
    monkeypatch.setattr(utils, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(
        utils, "get_experiment_by_name", lambda name: types.SimpleNamespace(experiment_id="1")
    )
    run = types.SimpleNamespace(info=types.SimpleNamespace(run_id="nested"))
    monkeypatch.setattr(utils, "start_run", lambda nested=False: contextlib.nullcontext(run))
    monkeypatch.setattr(utils, "log_param", lambda *args: None)
    monkeypatch.setattr(utils, "log_artifact", lambda *args, **kwargs: None)
    return folder


@pytest.mark.unit
def test_jupyter_listens_on_loopback_and_keeps_the_xsrf_check(jupyter_environment, popen):
    result = utils.start_jupyter_logic(str(jupyter_environment), "run-1", port=9999)

    command = popen[0]
    assert result["notebook_url"] == "http://localhost:9999/tree/EDA_manual.ipynb"
    assert "--ip=127.0.0.1" in command
    assert "--port=9999" in command
    assert not any("xsrf" in argument.lower() for argument in command)


@pytest.fixture
def run_exists(monkeypatch):
    monkeypatch.setattr(views.mlflow, "get_run", lambda run_id: object())


def post_jupyter(client, folder, **extra):
    body = {"experiment_dir": str(folder), "run_id": "run-1", **extra}
    return client.post("/api/start-jupyter/", json.dumps(body), content_type="application/json")


@pytest.fixture
def folder(tmp_path, settings):
    base = tmp_path / "experimentos"
    experiment = base / "Exp_1"
    experiment.mkdir(parents=True)
    settings.EXPERIMENTS_DIR = str(base)
    return experiment


@pytest.mark.django_db
@pytest.mark.integration
@pytest.mark.parametrize(
    "port",
    [0, 80, 1023, 65536, -1, "8888", "8888 --ip=0.0.0.0", 8888.5, None, True, [8888]],
)
def test_the_jupyter_view_refuses_a_port_that_is_not_an_unprivileged_integer(
    client, monkeypatch, folder, run_exists, port
):
    started = []
    monkeypatch.setattr(views, "start_jupyter_logic", lambda **kwargs: started.append(kwargs))

    response = post_jupyter(client, folder, port=port)

    assert response.status_code == 400
    assert response.json() == {
        "success": False,
        "error": "El puerto debe ser un entero entre 1024 y 65535.",
    }
    assert started == []


@pytest.mark.django_db
@pytest.mark.integration
@pytest.mark.parametrize("port", [1024, 8888, 65535])
def test_the_jupyter_view_accepts_the_limits_of_the_range(client, monkeypatch, folder, run_exists, port):
    result = {"success": True, "notebook_url": "u", "notebook_path": "p"}
    calls = []
    monkeypatch.setattr(views, "start_jupyter_logic", lambda **kwargs: calls.append(kwargs) or result)

    response = post_jupyter(client, folder, port=port)

    assert response.status_code == 200
    assert calls[0]["port"] == port
