"""Steps that overlap wait for each other instead of sharing MLflow's active run (#117).

MLflow keeps the active run in a list shared by the whole process, and each request runs
in its own thread. Git, DVC and MLflow run for real, and both apps are covered because
they share the lock.
"""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as StillWaiting
from types import SimpleNamespace

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from mlflow.tracking import MlflowClient

from api import run_lock, services, utils, views
from apiTimeSeries import services as ts_services
from apiTimeSeries import views as ts_views

pytestmark = [pytest.mark.integration, pytest.mark.requires_mlflow, pytest.mark.requires_dvc]

DEFAULT_EXPERIMENT_ID = "0"
CSV = b"date,x,y\n2026-01-01,1,2\n2026-01-02,3,4\n2026-01-03,5,6\n"


def csv_file():
    return SimpleUploadedFile("data.csv", CSV)


def clean(folder):
    return services.upload_and_clean_csv_logic(
        csv_file=csv_file(), experiment_dir=folder, eliminar_duplicados=False,
        filtrar_outliers=False, relleno_valores_numericos="dejar", valor_imputacion=None,
    )


def ts_clean(folder):
    return ts_services.PreProcessingService().upload_and_clean_csv_logic(
        csv_file=csv_file(), experiment_dir=folder, optional_methods=[],
    )


APPS = [
    SimpleNamespace(services=services, views=views, clean=clean),
    SimpleNamespace(services=ts_services, views=ts_views, clean=ts_clean),
]


@pytest.fixture(params=APPS, ids=["classification", "time series"])
def app(request):
    return request.param


@pytest.fixture
def new_experiment(tmp_path, settings, monkeypatch, isolated_mlflow):
    settings.EXPERIMENTS_DIR = str(tmp_path)
    monkeypatch.setenv("EXPERIMENTS_DIR", str(tmp_path))

    def create():
        created = services.create_experiment_logic(str(tmp_path))
        services.init_dvc_logic(created["experiment_dir"])
        services.configure_dvc_remote_logic(created["experiment_dir"])
        return created["experiment_dir"], created["mlflow_experiment_id"]

    return create


@pytest.fixture
def paused_step(app, monkeypatch):
    """Stop the first step inside its MLflow run until `resume` is set."""
    pause = SimpleNamespace(reached=threading.Event(), resume=threading.Event())
    log_param = app.services.log_param

    def pausing(*args, **kwargs):
        if not pause.reached.is_set():
            pause.reached.set()
            assert pause.resume.wait(120)
        return log_param(*args, **kwargs)

    monkeypatch.setattr(app.services, "log_param", pausing)
    return pause


def overlap(paused_step, first, second):
    """Run `second` while `first` is inside its run, and return both results."""
    with ThreadPoolExecutor(2) as pool:
        try:
            running = pool.submit(first)
            assert paused_step.reached.wait(120)
            waiting = pool.submit(second)
            with pytest.raises(StillWaiting):
                waiting.result(timeout=3)
        finally:
            paused_step.resume.set()
        return running.result(), waiting.result()


def train_request(rf, folder):
    return rf.post("/train-model/", {"file": csv_file(), "data": json.dumps({"experiment_dir": folder})})


def only_run(experiment_id):
    runs = MlflowClient().search_runs([experiment_id])
    assert [run.info.status for run in runs] == ["FINISHED"]
    return runs[0]


def test_a_step_waits_for_the_one_that_is_running(app, new_experiment, paused_step):
    (folder, experiment_id), (other, other_id) = new_experiment(), new_experiment()

    first, second = overlap(paused_step, lambda: app.clean(folder), lambda: app.clean(other))

    for result, id_ in ((first, experiment_id), (second, other_id)):
        run = only_run(id_)
        assert run.info.run_id == result["run_id"]
        assert run.data.params["step"] == "data_cleaning"
    assert MlflowClient().search_runs([DEFAULT_EXPERIMENT_ID]) == []


def test_training_does_not_end_the_run_of_another_step(app, new_experiment, paused_step, rf, monkeypatch):
    folder, experiment_id = new_experiment()
    owner = views if app.views is views else ts_views.trainModelService
    monkeypatch.setattr(owner, "train_model_logic", lambda **kwargs: {"run_id": "trained"})
    request = train_request(rf, folder)

    first, response = overlap(paused_step, lambda: app.clean(folder), lambda: app.views.train_model(request))

    assert response.status_code == 200
    assert only_run(experiment_id).info.run_id == first["run_id"]
    assert MlflowClient().search_runs([DEFAULT_EXPERIMENT_ID]) == []


@pytest.fixture
def busy(monkeypatch):
    """Another thread holds the turn, as a long training would, and the wait is short."""
    monkeypatch.setattr(run_lock, "WAIT_SECONDS", 0.2)
    taken, release = threading.Event(), threading.Event()

    def hold():
        with run_lock.mlflow_step():
            taken.set()
            release.wait(120)

    thread = threading.Thread(target=hold)
    thread.start()
    assert taken.wait(10)
    yield
    release.set()
    thread.join()


def test_a_step_stops_waiting_after_the_limit(app, new_experiment, busy):
    folder, experiment_id = new_experiment()

    with pytest.raises(run_lock.StepInProgressError, match="Hay otro paso en ejecución"):
        app.clean(folder)

    assert MlflowClient().search_runs([experiment_id]) == []


def test_training_answers_500_with_the_reason_after_the_limit(app, new_experiment, busy, rf):
    folder, _ = new_experiment()

    response = app.views.train_model(train_request(rf, folder))

    assert response.status_code == 500
    body = json.loads(response.content)
    assert set(body) == {"status", "message", "error_details"}
    assert "Hay otro paso en ejecución" in body["error_details"]


def test_requests_that_do_not_train_are_answered_without_waiting(app, busy, rf, monkeypatch, tmp_path):
    def no_turn(*args, **kwargs):
        raise AssertionError("asked for the turn")

    monkeypatch.setattr(app.views, "run_training", no_turn)

    assert app.views.train_model(rf.get("/train-model/")).status_code == 405
    assert app.views.train_model(rf.post("/train-model/")).status_code == 400
    # The manual EDA does not take the turn: its run can live next to another one.
    with pytest.raises(FileNotFoundError):
        utils.start_jupyter_logic(str(tmp_path / "missing"), "run")


def test_the_turn_is_released_when_a_step_fails(monkeypatch):
    monkeypatch.setattr(run_lock, "WAIT_SECONDS", 5)
    with pytest.raises(ZeroDivisionError):
        run_lock.one_mlflow_step_at_a_time(lambda: 1 / 0)()

    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(run_lock.one_mlflow_step_at_a_time(lambda: "ran")).result() == "ran"
