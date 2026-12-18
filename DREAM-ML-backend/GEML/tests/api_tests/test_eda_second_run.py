"""Classification EDA runs against a real git repository (#105).

git runs for real in a temporary experiment repo. `dvc add` is replaced by a fake that
writes `<file>.dvc` with the file's md5, so the .dvc file changes only when the data
does, as with DVC. `dvc push`, MLflow, CodeCarbon, ydata-profiling and Sweetviz are
mocked. Same approach as tests/apiTimeSeries_tests/test_eda_second_run.py (#57).
"""
import hashlib
import json
import subprocess
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import codecarbon
import numpy as np
import pytest

from api import services
from api.services import generate_eda_logic

pytestmark = pytest.mark.integration

REAL_RUN = subprocess.run
YDATA_PATH = "eda_reports/ydata_report_eda.html"
SWEETVIZ_PATH = "eda_reports/sweetviz_report_eda.html"


def _git(repo, *args):
    return REAL_RUN(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


def _fake_dvc_add(path):
    with open(path, "rb") as f:
        digest = hashlib.md5(f.read()).hexdigest()
    with open(f"{path}.dvc", "w") as f:
        f.write(f"outs:\n- md5: {digest}\n")


@pytest.fixture
def experiment_dir(tmp_path):
    """An experiment repo as the cleaning step leaves it: processed CSV and versioned config."""
    repo = tmp_path / "cl_experiment"
    (repo / "processed").mkdir(parents=True)
    (repo / "processed" / "processed_eda_iris.csv").write_text(
        "sepal_length,sepal_width,species\n5.1,3.5,setosa\n6.2,2.9,versicolor\n5.9,3.0,virginica\n"
    )
    config = repo / "pipeline_config.json"
    config.write_text(json.dumps({"steps": [{"step": "data_cleaning"}]}, indent=4))

    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    _fake_dvc_add(str(config))
    _git(repo, "add", "pipeline_config.json.dvc")
    _git(repo, "commit", "-q", "-m", "Update pipeline_config.json after data_cleaning step")
    return repo


@pytest.fixture
def report_html():
    """Content the fake reports write; a test can change it to simulate new data."""
    return {"content": "<html>report v1</html>"}


@pytest.fixture(autouse=True)
def mocked_externals(monkeypatch, report_html):
    def fake_run(cmd, *args, **kwargs):
        if cmd[0] == "git":
            return REAL_RUN(cmd, *args, capture_output=True, text=True, **kwargs)
        if cmd[:2] == ["dvc", "add"]:
            _fake_dvc_add(cmd[2])
        return subprocess.CompletedProcess(cmd, 0)

    def write_report(path):
        with open(path, "w") as f:
            f.write(report_html["content"])

    class FakeProfileReport:
        def __init__(self, df, **kwargs):
            pass

        def to_file(self, path):
            write_report(path)

    class FakeSweetvizReport:
        def show_html(self, filepath, open_browser):
            write_report(filepath)

    class FakeTracker:
        _total_energy = 0.0
        final_emissions = 0.0

        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def stop(self):
            pass

    # Plain objects, not MagicMock return_value: the session fixture in conftest.py sets
    # return_value on the MagicMock class, which breaks return_value on every MagicMock.
    run = SimpleNamespace(info=SimpleNamespace(run_id="nested-run-id"))
    fake_mlflow = MagicMock()
    fake_mlflow.get_experiment_by_name = lambda name: SimpleNamespace(experiment_id="1")

    monkeypatch.setattr(services.subprocess, "run", fake_run)
    monkeypatch.setattr(services, "ProfileReport", FakeProfileReport)
    monkeypatch.setattr(services.sv, "analyze", lambda df: FakeSweetvizReport())
    monkeypatch.setattr(codecarbon, "EmissionsTracker", FakeTracker)
    monkeypatch.setattr(services, "mlflow", fake_mlflow)
    monkeypatch.setattr(services, "set_tracking_uri", MagicMock())
    monkeypatch.setattr(services, "start_run", lambda **kwargs: nullcontext(run))
    for name in ("log_param", "log_metric", "log_artifact"):
        monkeypatch.setattr(services, name, MagicMock())


def _commit_subjects(repo):
    return _git(repo, "log", "--format=%s").splitlines()[::-1]


def _eda_steps(repo):
    config = json.loads((repo / "pipeline_config.json").read_text())
    return [step for step in config["steps"] if step["step"] == "generate_eda"]


def test_first_run_commits_reports_then_config(experiment_dir):
    result = generate_eda_logic("eda", str(experiment_dir), "run-id")

    assert result == {
        "success": True,
        "ydata_report_path": YDATA_PATH,
        "sweetviz_report_path": SWEETVIZ_PATH,
        "run_id": "nested-run-id",
    }
    assert _commit_subjects(experiment_dir)[1:] == [
        "Add EDA reports for dataset_type 'eda'",
        "Update pipeline_config.json after generate_eda step",
    ]
    assert len(_eda_steps(experiment_dir)) == 1


def test_second_run_on_unchanged_data_succeeds(experiment_dir):
    first = generate_eda_logic("eda", str(experiment_dir), "run-id")
    commits_after_first = len(_commit_subjects(experiment_dir))

    second = generate_eda_logic("eda", str(experiment_dir), "run-id")

    assert second == first
    # Only the pipeline_config commit: the report .dvc files did not change.
    assert _commit_subjects(experiment_dir)[commits_after_first:] == [
        "Update pipeline_config.json after generate_eda step",
    ]
    assert len(_eda_steps(experiment_dir)) == 2


def test_regenerated_report_is_still_committed(experiment_dir, report_html):
    generate_eda_logic("eda", str(experiment_dir), "run-id")
    commits_after_first = len(_commit_subjects(experiment_dir))

    (experiment_dir / YDATA_PATH).unlink()
    report_html["content"] = "<html>report v2</html>"
    generate_eda_logic("eda", str(experiment_dir), "run-id")

    assert _commit_subjects(experiment_dir)[commits_after_first:] == [
        "Add EDA reports for dataset_type 'eda'",
        "Update pipeline_config.json after generate_eda step",
    ]


@pytest.fixture
def numpy_error_state():
    """The NumPy error state before the test; restored after, even if the test fails."""
    state = np.geterr()
    yield state
    np.seterr(**state)


def _sweetviz_that_raises_on_float_errors(monkeypatch, fail_on_show=False):
    """Sweetviz calls np.seterr(all="raise") while it builds a report (#110)."""

    class Report:
        def show_html(self, filepath, open_browser):
            if fail_on_show:
                raise ValueError("cannot write the report")
            with open(filepath, "w") as f:
                f.write("<html>report</html>")

    def analyze(df):
        np.seterr(all="raise")
        return Report()

    monkeypatch.setattr(services.sv, "analyze", analyze)


def test_eda_leaves_the_numpy_error_state_as_it_found_it(
    experiment_dir, monkeypatch, numpy_error_state
):
    _sweetviz_that_raises_on_float_errors(monkeypatch)

    generate_eda_logic("eda", str(experiment_dir), "run-id")

    assert np.geterr() == numpy_error_state


def test_numpy_error_state_is_restored_when_sweetviz_fails(
    experiment_dir, monkeypatch, numpy_error_state
):
    _sweetviz_that_raises_on_float_errors(monkeypatch, fail_on_show=True)

    with pytest.raises(RuntimeError, match="Sweetviz"):
        generate_eda_logic("eda", str(experiment_dir), "run-id")

    assert np.geterr() == numpy_error_state
