"""EDA runs against a real git repository (#57).

git runs for real in a temporary experiment repo. `dvc add` is replaced by a fake that
writes `<file>.dvc` with the file's md5, so the .dvc file changes only when the data
does, as with DVC. `dvc push`, MLflow and ydata-profiling are mocked.
"""
import hashlib
import json
import subprocess
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from apiTimeSeries import services
from apiTimeSeries.services import EdaService

REAL_RUN = subprocess.run
REPORT_PATH = "eda_reports/ydata_report_eda.html"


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
    repo = tmp_path / "ts_experiment"
    (repo / "processed").mkdir(parents=True)
    (repo / "processed" / "processed_eda_sales.csv").write_text(
        "date,sales\n2024-01-01,10\n2024-01-02,12\n2024-01-03,11\n"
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
    """Content the fake ProfileReport writes; a test can change it to simulate new data."""
    return {"content": "<html>report v1</html>"}


@pytest.fixture(autouse=True)
def mocked_externals(monkeypatch, report_html):
    def fake_run(cmd, *args, **kwargs):
        if cmd[0] == "git":
            return REAL_RUN(cmd, *args, capture_output=True, text=True, **kwargs)
        if cmd[:2] == ["dvc", "add"]:
            _fake_dvc_add(cmd[2])
        return subprocess.CompletedProcess(cmd, 0)

    class FakeProfileReport:
        def __init__(self, df, **kwargs):
            pass

        def to_file(self, path):
            with open(path, "w") as f:
                f.write(report_html["content"])

    # Plain objects, not MagicMock return_value: the session fixture in conftest.py sets
    # return_value on the MagicMock class, which breaks return_value on every MagicMock.
    run = SimpleNamespace(info=SimpleNamespace(run_id="nested-run-id"))
    fake_mlflow = MagicMock()
    fake_mlflow.get_experiment_by_name = lambda name: SimpleNamespace(experiment_id="1")

    monkeypatch.setattr(services.subprocess, "run", fake_run)
    monkeypatch.setattr(services, "ProfileReport", FakeProfileReport)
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


def test_first_run_commits_report_then_config(experiment_dir):
    result = EdaService().generate_eda_logic("eda", str(experiment_dir), "run-id")

    assert result == {"success": True, "ydata_report_path": REPORT_PATH, "run_id": "nested-run-id"}
    assert _commit_subjects(experiment_dir)[1:] == [
        "Add EDA reports for dataset_type 'eda'",
        "Update pipeline_config.json after generate_eda step",
    ]
    assert len(_eda_steps(experiment_dir)) == 1


def test_second_run_on_unchanged_data_succeeds(experiment_dir):
    service = EdaService()
    first = service.generate_eda_logic("eda", str(experiment_dir), "run-id")
    commits_after_first = len(_commit_subjects(experiment_dir))

    second = service.generate_eda_logic("eda", str(experiment_dir), "run-id")

    assert second == first
    # Only the pipeline_config commit: the report .dvc did not change, so there is no EDA commit.
    assert _commit_subjects(experiment_dir)[commits_after_first:] == [
        "Update pipeline_config.json after generate_eda step",
    ]
    assert len(_eda_steps(experiment_dir)) == 2


def test_regenerated_report_is_still_committed(experiment_dir, report_html):
    service = EdaService()
    service.generate_eda_logic("eda", str(experiment_dir), "run-id")
    commits_after_first = len(_commit_subjects(experiment_dir))

    (experiment_dir / REPORT_PATH).unlink()
    report_html["content"] = "<html>report v2</html>"
    service.generate_eda_logic("eda", str(experiment_dir), "run-id")

    assert _commit_subjects(experiment_dir)[commits_after_first:] == [
        "Add EDA reports for dataset_type 'eda'",
        "Update pipeline_config.json after generate_eda step",
    ]
