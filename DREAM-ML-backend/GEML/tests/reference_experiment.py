"""Summarize everything an experiment records and compare it with a stored file (#182).

`summarize` reads `pipeline_config.json`, the Git history and MLflow. Values that change in
every run (dates, ids, temporary paths, energy) become fixed markers, and metric values too:
the reference metrics tests cover them. Only the names of the metrics are kept.
"""
import difflib
import json
import re
import subprocess
from pathlib import Path

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from mlflow.tracking import MlflowClient

MARKERS = [
    (re.compile(r"Exp_\d{8}_\d{6}_[0-9a-f]{8}"), "<experiment>"),
    (re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+"), "<datetime>"),
    (re.compile(r"(?<!\d)\d{8}_\d{6}(?!\d)"), "<timestamp>"),
    (re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])"), "<id>"),
]
# Their keys are compared, but not their values.
VALUES_NOT_COMPARED = {"val_metrics", "test_metrics", "energy_metrics"}


class FakeProfileReport:
    """Stands in for ydata-profiling, which is slow and does not change what is recorded."""

    def __init__(self, df, **kwargs):
        pass

    def to_file(self, path):
        Path(path).write_text("<html>ydata report</html>")


def stable(value, base_dir):
    """Replace the parts of a value that change in every run."""
    if isinstance(value, dict):
        return {
            key: {name: "<value>" if number is not None else None for name, number in item.items()}
            if key in VALUES_NOT_COMPARED else stable(item, base_dir)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [stable(item, base_dir) for item in value]
    if isinstance(value, str):
        value = value.replace(str(base_dir), "<base>")
        for pattern, marker in MARKERS:
            value = pattern.sub(marker, value)
    return value


def read_commits(folder):
    """Every commit from first to last: its message and its files with their status."""
    log = subprocess.run(
        ["git", "log", "--reverse", "--name-status", "--format=%x01%s"],
        cwd=folder, check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout
    commits = [entry.strip().splitlines() for entry in log.split("\x01")[1:]]
    return [{"message": lines[0], "files": [line for line in lines[1:] if line]} for lines in commits]


def read_artifacts(client, run_id, path=None):
    paths = []
    for item in client.list_artifacts(run_id, path):
        paths += read_artifacts(client, run_id, item.path) if item.is_dir else [item.path]
    return sorted(paths)


def read_dataset(entry):
    dataset = entry.dataset
    return {
        "name": dataset.name,
        "context": {tag.key: tag.value for tag in entry.tags},
        # A dataset without a source records the test command and the user instead.
        "source": None if dataset.source_type == "code" else dataset.source,
        "schema": json.loads(dataset.schema),
        "profile": json.loads(dataset.profile),
    }


def read_run(client, run):
    tags = run.data.tags
    return {
        "status": run.info.status,
        "params": run.data.params,
        "metrics": sorted(name for name in run.data.metrics if not name.startswith("system/")),
        "tags": {k: v for k, v in tags.items() if not k.startswith("mlflow.") or k == "mlflow.note.content"},
        "datasets": sorted((read_dataset(d) for d in run.inputs.dataset_inputs), key=json.dumps),
        "artifacts": read_artifacts(client, run.info.run_id),
    }


def read_models(client):
    return [
        {
            "name": model.name,
            "description": model.description,
            "tags": model.tags,
            "versions": [
                {"version": version.version, "source": version.source}
                for version in client.search_model_versions(f"name='{model.name}'")
            ],
        }
        for model in client.search_registered_models()
    ]


def summarize(folder):
    """Describe what the experiment in `folder` recorded, without the values that change."""
    folder = Path(folder)
    client = MlflowClient(tracking_uri=f"sqlite:///{(folder.parent / 'shared_mlflow.db').as_posix()}")
    experiment = client.get_experiment_by_name(folder.name)
    runs = client.search_runs([experiment.experiment_id], order_by=["attributes.start_time ASC"])
    config = json.loads((folder / "pipeline_config.json").read_text(encoding="utf-8"))
    config["server_timezone"] = "<timezone>"
    return stable({
        "pipeline_config": config,
        "commits": read_commits(folder),
        "mlflow_runs": [read_run(client, run) for run in runs],
        "registered_models": read_models(client),
    }, folder.parent)


def differences(stored, obtained):
    """Lines missing (-) or added (+) in `obtained`, with the lines around them."""
    before, after = (
        json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False).splitlines()
        for summary in (stored, obtained)
    )
    return list(difflib.unified_diff(before, after, "stored", "obtained", lineterm=""))


def assert_matches(path, obtained):
    stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    found = differences(stored, obtained)
    if found:
        pytest.fail("\n".join([f"The experiment does not match {path.name}", *found]), pytrace=False)


def new_experiment(base, settings, monkeypatch, app_services):
    """Create an experiment with DVC and its remote, as the first steps of both apps do."""
    from api import services

    base.mkdir()
    settings.EXPERIMENTS_DIR = str(base)
    monkeypatch.setenv("EXPERIMENTS_DIR", str(base))
    monkeypatch.setattr(app_services, "ProfileReport", FakeProfileReport)
    folder = services.create_experiment_logic(str(base))["experiment_dir"]
    services.init_dvc_logic(folder)
    services.configure_dvc_remote_logic(folder)
    return folder


def uploaded(folder, relative_path):
    """A file of the experiment as the browser would upload it to the next step."""
    path = Path(folder, relative_path)
    return SimpleUploadedFile(path.name, path.read_bytes())
