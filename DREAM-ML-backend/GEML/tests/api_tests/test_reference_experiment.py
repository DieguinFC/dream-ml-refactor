"""A classification experiment records the same as the stored reference (#182).

It runs every step through the functions the endpoints call, with real Git, DVC, MLflow and
Sweetviz, and trains a logistic regression. See `reference_experiment.py` for what is compared.
When a fix changes what is recorded on purpose, update the stored file in the same PR; do not
update it to make a refactor pass.
"""
import copy
import json
from pathlib import Path

import pandas as pd
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from reference_experiment import assert_matches, differences, new_experiment, stable, summarize, uploaded

from api import services

REFERENCE = Path(__file__).parent / "data" / "reference_experiment.json"
TARGET = "target"


def dataset_csv():
    """60 rows with a category, a text target, one missing number and one repeated row."""
    rows = [
        {
            "x1": round(i / 10 + (i % 2) * 0.5, 2),
            "x2": (i * 3) % 5,
            "color": ["blue", "green", "red"][i % 3],
            TARGET: ["no", "yes"][i % 2],
        }
        for i in range(60)
    ]
    rows[7]["x2"] = None
    return pd.DataFrame([*rows, rows[0]]).to_csv(index=False).encode()


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.requires_dvc
@pytest.mark.requires_mlflow
def test_experiment_matches_the_reference(tmp_path, settings, monkeypatch, isolated_mlflow, record_property):
    folder = new_experiment(tmp_path / "experimentos", settings, monkeypatch, services)
    cleaned = services.upload_and_clean_csv_logic(
        csv_file=SimpleUploadedFile("data.csv", dataset_csv()),
        experiment_dir=folder,
        eliminar_duplicados=True,
        filtrar_outliers=False,
        relleno_valores_numericos="media",
        valor_imputacion=None,
    )
    services.generate_eda_logic("eda", folder, cleaned["run_id"])
    encoded = services.encode_csv_logic(
        csv_file=uploaded(folder, cleaned["processed_eda_path"]),
        experiment_dir=folder,
        input_features=["x1", "x2", "color"],
        target_variables=[TARGET],
        apply_target_ohe=False,
        apply_target_label=True,
    )
    columns = pd.read_csv(Path(folder, encoded["processed_train_path"])).columns
    services.train_model_logic(uploaded(folder, encoded["processed_train_path"]), {
        "experiment_dir": folder,
        "algorithm": "logistic",
        "model_name": "ReferenceModel",
        "input_features": [column for column in columns if column != TARGET],
        "target_variable": TARGET,
        "problem_type": "binary",
        # As the training card sends them, with values other than the defaults.
        "params": {"regularization": "0.5", "maxIter": "200", "solver": "liblinear"},
        "hyperparameter_search_strategy": "none",
    })

    obtained = summarize(folder)

    record_property("summary", json.dumps(obtained))
    assert_matches(REFERENCE, obtained)


SUMMARY = {
    "pipeline_config": {"steps": [{"step": "data_cleaning", "parameters": {"a": 1, "b": 2}}]},
    "commits": [{"message": "first", "files": ["A\ta.dvc"]}, {"message": "second", "files": ["A\tb.dvc"]}],
    "mlflow_runs": [{"params": {"step": "data_cleaning"}, "artifacts": ["raw_data/data.csv"]}],
}


def remove_key(summary):
    del summary["pipeline_config"]["steps"][0]["parameters"]["b"]


def reorder_commits(summary):
    summary["commits"].reverse()


def rename_param(summary):
    summary["mlflow_runs"][0]["params"] = {"stage": "data_cleaning"}


def rename_artifact(summary):
    summary["mlflow_runs"][0]["artifacts"] = ["raw/data.csv"]


@pytest.mark.unit
@pytest.mark.parametrize("change, expected", [
    (remove_key, '-     "b": 2'),
    (reorder_commits, '+   "message": "second"'),
    (rename_param, '+    "stage": "data_cleaning"'),
    (rename_artifact, '-    "raw_data/data.csv"'),
])
def test_a_change_is_noticed_and_shown(change, expected):
    changed = copy.deepcopy(SUMMARY)
    change(changed)

    assert differences(SUMMARY, copy.deepcopy(SUMMARY)) == []
    assert expected in differences(SUMMARY, changed)


@pytest.mark.unit
def test_only_the_values_that_change_in_every_run_are_replaced():
    recorded = {
        "path": "/tmp/run1/Exp_20270101_120000_0123abcd/trained/dataset_20270101_120001.csv",
        "created_at": "2027-01-01T12:00:00.123456",
        "run_id": "0123456789abcdef0123456789abcdef",
        "val_metrics": {"accuracy": 0.9, "roc_auc": None},
        "first_date": "2026-01-01",
        "C": 1.0,
    }

    assert stable(recorded, "/tmp/run1") == {
        "path": "<base>/<experiment>/trained/dataset_<timestamp>.csv",
        "created_at": "<datetime>",
        "run_id": "<id>",
        "val_metrics": {"accuracy": "<value>", "roc_auc": None},
        "first_date": "2026-01-01",
        "C": 1.0,
    }
