"""Reference metrics of the classification algorithms (#177).

Each algorithm is really trained on fixed data and its validation and test metrics are
compared with `data/reference_metrics.json`, so that moving the training code cannot
change its results unnoticed. Only the model registry is replaced.

The stored values were measured in CI, where the comparison runs. Do not update them to
make a refactor pass: they only change together with a dependency upgrade or a fix that
changes the results on purpose. Every test adds its metrics to the JUnit report of the
backend job, and a failure prints them ready to be stored.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock

import mlflow
import mlflow.sklearn  # replaces the lazy loader, so that log_model can be patched
import mlflow.xgboost
import numpy as np
import pandas as pd
import pytest

from api import train

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.requires_mlflow]

REFERENCE = json.loads((Path(__file__).parent / "data" / "reference_metrics.json").read_text())
FEATURES = [f"f{i}" for i in range(6)]
METRICS = {
    f"{split}_{name}"
    for split in ("val", "test")
    for name in ("accuracy", "f1", "precision", "recall", "roc_auc")
}

TRAINERS = {
    "logistic": train.train_logistic_regression_model,
    "mlp": train.train_mlp_model,
    "xgboost": train.train_xgboost_model,
}
PARAMS = {
    "logistic": {"regularization": "1.0", "maxIter": "200", "solver": "lbfgs"},
    "mlp": {"hidden_layer_sizes": "8", "activation": "relu", "solver": "adam", "maxIter": "200"},
    "xgboost": {
        "learning_rate": "0.1", "n_estimators": "60", "max_depth": "3",
        "subsample": "0.8", "colsample_bytree": "0.8",
    },
}
BAYESIAN = {
    "hyperparameter_search_strategy": "bayesian",
    "bayesian_config": {"n_trials": 5, "n_initial_points": 3},
}
CASES = {
    "logistic-binary": {},
    "mlp-binary": {},
    "xgboost-binary": {},
    "mlp-multiclass": {"problem_type": "multiclass"},
    "xgboost-multiclass": {"problem_type": "multiclass"},
    "logistic-bayesian": BAYESIAN,
    "mlp-bayesian": BAYESIAN,
    "xgboost-bayesian": BAYESIAN,
}
# One hyperparameter per algorithm, far enough from PARAMS to change the metrics.
CHANGED = {
    "logistic": {"regularization": "0.001"},
    "mlp": {"hidden_layer_sizes": "2"},
    "xgboost": {"max_depth": "1"},
}


def dataset():
    """600 rows with a linear and a non-linear signal, and noise so that no model is perfect."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(600, len(FEATURES)))
    score = x[:, 0] + 0.8 * x[:, 1] * x[:, 2] - 0.5 * x[:, 3] + rng.normal(scale=0.7, size=600)
    frame = pd.DataFrame(x, columns=FEATURES)
    frame["binary"] = (score > 0).astype(int)
    frame["multiclass"] = np.digitize(score, [-0.7, 0.7])
    return frame


@pytest.fixture
def measure(tmp_path, isolated_mlflow, monkeypatch, record_property):
    """Train an algorithm, report its metrics and return them."""
    monkeypatch.setattr(train.mlflow.sklearn, "log_model", MagicMock())
    monkeypatch.setattr(train.mlflow.xgboost, "log_model", MagicMock())
    monkeypatch.setattr(train, "MlflowClient", MagicMock())
    path = tmp_path / "data.csv"
    dataset().to_csv(path, index=False)

    def run(algorithm, params, **options):
        data = {
            "input_features": FEATURES,
            "target_variable": options.get("problem_type", "binary"),
            "model_name": "Reference",
            "params": params,
            **options,
        }
        mlflow.set_experiment("reference-metrics")
        with mlflow.start_run():
            result = TRAINERS[algorithm](str(path), data, str(tmp_path / "experiment"))
        metrics = {
            name: float(value)
            for name, value in sorted({**result["val_metrics"], **result["test_metrics"]}.items())
        }
        record_property("metrics", json.dumps(metrics))
        return metrics

    return run


def differences(case, obtained):
    """Describe each metric of `case` that is outside the tolerance of its algorithm."""
    tolerance = REFERENCE["tolerance"][case.split("-")[0]]
    expected = REFERENCE["metrics"].get(case, {})
    return [
        f"{name}: expected {expected.get(name)}, obtained {value}"
        for name, value in obtained.items()
        if name not in expected or abs(value - expected[name]) > tolerance
    ]


@pytest.mark.parametrize("case", CASES)
def test_metrics_match_the_reference(measure, case):
    algorithm = case.split("-")[0]

    obtained = measure(algorithm, PARAMS[algorithm], **CASES[case])

    assert set(obtained) == METRICS
    found = differences(case, obtained)
    if found:
        stored = json.dumps({case: obtained}, indent=2)
        pytest.fail("\n".join([f"{case} changed", *found, "Obtained:", stored]), pytrace=False)


@pytest.mark.parametrize("algorithm", CHANGED)
def test_a_changed_hyperparameter_is_noticed(measure, algorithm):
    case = f"{algorithm}-binary"

    obtained = measure(algorithm, {**PARAMS[algorithm], **CHANGED[algorithm]})

    assert case in REFERENCE["metrics"], f"No reference for {case}. Obtained: {obtained}"
    assert differences(case, obtained), f"The change went unnoticed: {obtained}"
