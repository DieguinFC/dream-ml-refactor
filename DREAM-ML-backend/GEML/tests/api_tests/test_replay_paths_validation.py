"""Path validation in the replay of ``run-pipeline`` for both apps (#133).

``experiment_name`` must be a single folder directly under EXPERIMENTS_DIR and the
raw file of the first step must be relative to that experiment. A config that breaks
either rule is refused before a new experiment is created or any command runs. A
valid replay is covered by test_pipeline_replay_classification.py and
test_pipeline_replay_timeseries.py.
"""

import os

import pytest

from api import services
from api.paths import ExperimentPathError, resolve_replay_source
from apiTimeSeries import services as ts_services

pytestmark = pytest.mark.unit


def config(name="Exp_old", raw="raw/data.csv"):
    step = {"outputs": {"raw_data": {"path": raw}}}
    return {"experiment_name": name, "steps": [step]}


@pytest.fixture
def base_dir(tmp_path, settings):
    base = tmp_path / "experimentos"
    base.mkdir()
    settings.EXPERIMENTS_DIR = str(base)
    return base


@pytest.fixture
def bad_names(base_dir):
    outside = base_dir.parent / "outside"
    outside.mkdir()
    names = {
        "dotdot": "../outside",
        "absolute": str(outside),
        "nested": "Exp_old/inner",
        "parent": "..",
        "current": ".",
        "empty": "",
        "not-a-string": 7,
    }
    link = base_dir / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
        names["symlink"] = "link"
    except OSError:  # creating symlinks needs extra privileges on Windows
        pass
    return names


BAD_NAMES = ["dotdot", "absolute", "nested", "parent", "current", "empty", "not-a-string", "symlink"]
BAD_RAW_PATHS = ["/etc/passwd", "../secret.csv", "raw/../../secret.csv", "..\\secret.csv", "\\share\\x.csv", ""]


@pytest.fixture(params=["classification", "time-series"])
def replay(request, base_dir, monkeypatch):
    """The replay function of each app, with every command and creation forbidden."""
    if request.param == "classification":
        module, run = services, services.run_pipeline_logic
    else:
        module, run = ts_services, ts_services.PipelineService().run_pipeline_logic

    def forbid(name):
        def fail(*args, **kwargs):
            pytest.fail(f"{name} ran for a config that should have been refused")

        return fail

    monkeypatch.setattr(module.subprocess, "run", forbid("subprocess.run"))
    monkeypatch.setattr(module, "create_experiment_logic", forbid("create_experiment_logic"))
    return run


@pytest.mark.parametrize("kind", BAD_NAMES)
def test_an_experiment_name_outside_the_base_is_refused(replay, base_dir, bad_names, kind):
    if kind not in bad_names:
        pytest.skip("symlinks need extra privileges on Windows, see #130")

    name = bad_names[kind]

    with pytest.raises(ExperimentPathError) as error:
        replay({"pipeline_config": config(name=name)})

    # The message must not repeat the requested name.
    if isinstance(name, str) and len(name) > 2:
        assert name not in str(error.value)


def test_a_missing_experiment_name_is_refused(replay):
    no_name = config()
    del no_name["experiment_name"]

    with pytest.raises(ExperimentPathError):
        replay({"pipeline_config": no_name})


@pytest.mark.parametrize("raw", BAD_RAW_PATHS)
def test_a_raw_path_that_leaves_the_experiment_is_refused(replay, raw):
    with pytest.raises(ExperimentPathError):
        replay({"pipeline_config": config(raw=raw)})


def test_nothing_is_created_for_a_refused_config(replay, base_dir):
    with pytest.raises(ExperimentPathError):
        replay({"pipeline_config": config(name="../outside")})

    assert list(base_dir.iterdir()) == []


@pytest.mark.parametrize(
    "raw", ["raw/data.csv", "data.csv", "raw/sub/../data.csv", "..data.csv", "raw/..data.csv"]
)
def test_a_source_experiment_that_does_not_exist_yet_is_accepted(base_dir, raw):
    source, relative = resolve_replay_source(config(raw=raw))

    assert source == os.path.join(os.path.realpath(base_dir), "Exp_old")
    assert relative == raw
