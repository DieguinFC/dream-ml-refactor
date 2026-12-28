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

from api import services, views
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


@pytest.fixture(params=["classification", "time series"])
def app(request):
    return {
        "classification": SimpleNamespace(services=services, views=views, clean=clean),
        "time series": SimpleNamespace(services=ts_services, views=ts_views, clean=ts_clean),
    }[request.param]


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

    def fake_training(*args, **kwargs):
        return {"run_id": "trained"}

    if app.views is views:
        monkeypatch.setattr(views, "train_model_logic", fake_training)
    else:
        monkeypatch.setattr(ts_views.trainModelService, "train_model_logic", fake_training)
    request = rf.post("/train-model/", {"file": csv_file(), "data": json.dumps({"experiment_dir": folder})})

    first, response = overlap(paused_step, lambda: app.clean(folder), lambda: app.views.train_model(request))

    assert response.status_code == 200
    assert only_run(experiment_id).info.run_id == first["run_id"]
    assert MlflowClient().search_runs([DEFAULT_EXPERIMENT_ID]) == []
