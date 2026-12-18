"""Tests for the ``isolated_mlflow`` fixture: a real SQLite MLflow store."""
import mlflow
import pytest
from mlflow.tracking import MlflowClient

pytestmark = pytest.mark.integration


@pytest.fixture
def state_before_fixture():
    """Record the MLflow state before ``isolated_mlflow`` and check it after.

    Fixtures tear down in reverse order, so when this one is requested first
    its teardown runs after the ``isolated_mlflow`` teardown.
    """
    uri = mlflow.get_tracking_uri()
    yield uri
    assert mlflow.get_tracking_uri() == uri
    assert mlflow.active_run() is None


def test_run_logged_through_fixture_can_be_read_back(isolated_mlflow, tmp_path):
    artifact = tmp_path / "note.txt"
    artifact.write_text("hello")

    mlflow.set_experiment("fixture-experiment")
    with mlflow.start_run(run_name="fixture-run") as run:
        mlflow.log_param("algorithm", "logistic_regression")
        mlflow.log_metric("accuracy", 0.9)
        mlflow.log_artifact(str(artifact))

    client = MlflowClient()
    stored = client.get_run(run.info.run_id)
    assert stored.info.status == "FINISHED"
    assert stored.data.params["algorithm"] == "logistic_regression"
    assert stored.data.metrics["accuracy"] == pytest.approx(0.9)
    assert [f.path for f in client.list_artifacts(run.info.run_id)] == ["note.txt"]


def test_store_and_artifacts_stay_under_tmp_path(isolated_mlflow, tmp_path):
    assert isolated_mlflow == tmp_path / "shared_mlflow.db"
    assert mlflow.get_tracking_uri().startswith("sqlite:///")

    artifact = tmp_path / "note.txt"
    artifact.write_text("hello")
    mlflow.set_experiment("location-check")
    with mlflow.start_run():
        mlflow.log_artifact(str(artifact))

    assert isolated_mlflow.is_file()
    assert (tmp_path / "mlruns").is_dir()


def test_tracking_uri_is_restored_and_no_run_stays_active(
    state_before_fixture, isolated_mlflow
):
    assert mlflow.get_tracking_uri() != state_before_fixture
    mlflow.start_run()  # left active on purpose: the fixture must end it
    assert mlflow.active_run() is not None
