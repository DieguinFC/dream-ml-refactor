# Backend architecture: current and target

Issue: #207 (task A5). Written against commit `a477b4a`. The decision is recorded in [ADR 0002](../adr/0002-backend-target-architecture.md), and the differences between both apps in [twin-functions.md](twin-functions.md).

## Current architecture

```mermaid
flowchart TD
    subgraph CL["api (classification)"]
        CV[views.py] --> CS[services.py<br/>five workflow functions]
        CS --> CT[train.py<br/>3 algorithms]
        CS --> CD[data_cleaning.py<br/>data_encoding.py]
        CS --> CU[utils.py<br/>DVC setup, progress, PDF, Jupyter, MLflow server]
        CS --> CP[paths.py<br/>run_lock.py]
    end
    subgraph TS["apiTimeSeries"]
        TV[views.py] --> TSV[services.py<br/>the same five functions]
        TSV --> TT[train.py<br/>4 algorithms]
        TSV --> TD[data_cleaning_utils.py<br/>data_encoding_utils.py]
    end
    TSV -- create_experiment_logic and two more --> CS
    TSV --> CU
    TSV --> CP
```

Arrows mean "imports". To keep the diagram readable, it leaves out `log_utils.py`, which the views and both `train.py` use, and that the views use `paths.py`, `run_lock.py` and, in `api`, `utils.py`.

**Shared today:** `paths.py`, `run_lock.py`, `log_utils.py`, most of `utils.py`, and three functions of `api/services.py` (`create_experiment_logic`, `processed_csv_for_eda` and `publish_encoded_dataset`).

**Duplicated today:** the five workflow functions, which are 83 % to 93 % equal, `_commit_if_staged` and `save_pipeline_config`.

| Problem | Effect |
|---|---|
| Each workflow function mixes files, DVC, Git, MLflow, energy, progress and the config | Changing one of them means editing up to ten functions, and testing one needs many mocks |
| The five functions exist twice | A fix reaches only one app. #115 was fixed in classification, and time series still has the bug (#208) |
| Time series imports from `api/services.py` | The service layer of one app depends on the service layer of the other |
| Algorithms are chosen with `if` / `elif`, and the replay guesses them from the name of the step | Adding an algorithm means editing the common workflow |
| The replay translates recorded options by hand | It loses options with no warning (#204, #209) |

## Target architecture

```mermaid
flowchart TD
    subgraph APPS["Apps"]
        CV[api/views.py] --> CS[api/services.py]
        TV[apiTimeSeries/views.py] --> TSV[apiTimeSeries/services.py]
        CS --> CA[api/algorithms.py] --> CT[api/train.py]
        TSV --> TA[apiTimeSeries/algorithms.py] --> TT[apiTimeSeries/train.py]
    end
    subgraph STEPS["api/steps: what each step does"]
        S[cleaning, encoding, eda, training, replay]
    end
    subgraph CORE["api/core: how it is stored and recorded"]
        C[paths, versioning, tracking, progress, pipeline_config]
    end
    CS --> S
    TSV --> S
    CA --> S
    TA --> S
    S --> C
    CT --> C
    TT --> C
```

The views also import `core` directly, to validate paths and to set up DVC. The diagram leaves it out.

**Import rule:** apps import `steps` and `core`, `steps` imports `core`, and `core` imports neither. `apiTimeSeries` stops importing from `api/services.py`. A short test added in B1 checks this rule.

### `api/core/`: infrastructure

It knows nothing about cleaning, models or views.

| Module | Responsibility | Comes from | Imported by | Task |
|---|---|---|---|---|
| `paths.py` | Validates paths and file names, and gives the names of the folders and files of an experiment | `api/paths.py` and the paths built by hand | `steps`, apps, the rest of `core` | B1 |
| `versioning.py` | Runs `dvc add`, `git add`, `git commit` and `dvc push` for a file, and sets up DVC | Both `services.py`, `api/utils.py` | `steps`, `pipeline_config.py`, views of DVC | B2 |
| `tracking.py` | Finds the MLflow experiment, starts the run, logs datasets, measures energy, and allows one step at a time | Both `services.py`, both `train.py`, `api/run_lock.py` | `steps`, both `train.py`, views of training | B3 |
| `progress.py` | Sends progress messages | The cleaning functions, `api/utils.py` | `steps` | B4 |
| `pipeline_config.py` | Reads the config, adds a step and versions it | Both `services.py`, both `train.py` | `steps`, both `train.py` | B5 |

`log_utils.py` stays where it is: it has one function and no dependencies, so every layer can import it.

### `api/steps/`: the workflow

One copy of each step. What is different between the apps arrives as an argument, as decided in `twin-functions.md`.

| Module | Receives from the app | Task |
|---|---|---|
| `cleaning.py` | The cleaning function, its options and which ones are logged (CL-1 to CL-3) | C1 |
| `encoding.py` | The encoding function, its options and an optional check before the run (EN-1 to EN-6) | C2 |
| `eda.py` | The list of reports to make, and the profiling options (ED-1 to ED-3) | C3 |
| `algorithm.py` | Nothing: it defines the `Algorithm` type and how to find one | C4 |
| `training.py` | The registry of the app (TR-1, TR-2) | C6 |
| `replay.py` | The four steps of the app, its registry, and how to read its recorded cleaning and encoding (RP-1 to RP-12) | C7 |

The replay also needs to create an experiment and make the PDF summary. `create_experiment_logic` and `generate_experiment_summary_pdf` move to `api/steps/` in C7, without changes, because `steps` cannot import from an app.

`services.py` keeps the current names and arguments in both apps, and only calls `steps` with the options of its app. Views do not notice the change.

## Registry of algorithms

Each app has an `algorithms.py` with its own registry, a dictionary of `Algorithm`. `xgboost` is in both, with different training functions.

```python
@dataclass(frozen=True)
class Algorithm:
    key: str                                      # the "algorithm" of the request
    step_name: str                                # the "step" recorded in pipeline_config.json
    train: Callable[[str, dict, str], dict]       # (dataset_path, data, experiment_dir)
    replay_input: Callable[[dict], dict]          # recorded step -> options for "train"
    check: Callable[[dict], None] | None = None   # before the run starts; ValueError means 400
```

- **Training:** looks for the key, runs `check`, starts the run and calls `train`. An unknown key gives the current message, with the keys of the registry in the same order.
- **Replay:** finds the algorithm with the recorded `algorithm`, and then with the name of the step, as time series does today (RP-9). `replay_input` turns the recorded step into the options of the training.
- **`train` returns** `val_metrics`, `test_metrics` and `model_path`, and logs in the active run.

The seven current training functions already receive those three arguments, so none has to be rewritten to enter the registry:

| App | `key` | `step_name` | `train` | `check` | Particular of `replay_input` |
|---|---|---|---|---|---|
| `api` | `logistic` | `train_logistic_regression` | `train_logistic_regression_model` | Bayesian trials | `C` and `max_iter` become `regularization` and `maxIter` |
| `api` | `mlp` | `train_mlp_model` | `train_mlp_model` | Bayesian trials | `max_iter` becomes `maxIter`; `problem_type` |
| `api` | `xgboost` | `train_xgboost` | `train_xgboost_model` | Bayesian trials | `problem_type` |
| `apiTimeSeries` | `arima` | `train_arima` | `train_arima_model` | Bayesian trials (#208) | `grid_search`; the metric of the search (#209) |
| `apiTimeSeries` | `xgboost` | `train_xgboost` | `train_xgboost_model` | Bayesian trials (#208) | `optimization_metric` |
| `apiTimeSeries` | `lstm` | `train_model` | `train_lstm_model` | Bayesian trials (#208) | Hyperparameters in `params`; `hyperparameter_search`; sequence length and early stopping (#209) |
| `apiTimeSeries` | `patchtsmixer` | `train_patchtsmixer` | `train_patchtsmixer_model` | None | `patchtsmixer_channels` |

LSTM receives the same arguments, but does not follow the last rule: it leaves the active run and returns a relative `model_path`. #210 fixes it before C5.

## Patterns and the problem that each one solves

| Pattern | Where | Problem |
|---|---|---|
| Strategy | `Algorithm.train`, `check` and `replay_input` | The common workflow knows the details of each algorithm |
| Registry | `algorithms.py` of each app | Adding an algorithm means editing a list, a chain of `if` / `elif` and the replay |
| Facade | `core/versioning.py` and `core/tracking.py` | The sequence of DVC and Git commands, and the setup of MLflow, are repeated in every step |
| Template Method, with functions instead of inheritance | `api/steps/` | Two copies of each workflow with small differences in the middle |

There are no base classes, dependency containers or automatic discovery of algorithms. With two apps and seven algorithms, functions and a dictionary are enough.

## Example: adding Random Forest to classification

| Place | Today | Target |
|---|---|---|
| `api/train.py` | The training function, and the one that draws its random search values | The same |
| `api/services.py`, import of the training functions | Edit | - |
| `api/services.py`, `supported_algorithms` in `train_model_logic` | Edit | - |
| `api/services.py`, branches of `train_model_logic` | Edit | - |
| `api/services.py`, names in `run_pipeline_logic` and `RECORDED_TO_TRAINING_NAMES` | Edit, only if the names of the step or of the options do not match | - |
| `api/algorithms.py` | - | One entry, with the function that reads its recorded step |
| `TrainCard.jsx` | Edit: see below | The same |
| `Dashboard.jsx`, help text with the names of the algorithms | Edit | The same |
| **Common workflow to edit** | **3 or 4 places in `api/services.py`** | **None** |

D3 checks it with a fictitious algorithm: it must be trained and replayed without touching `api/services.py` or `api/steps/`.

**What this phase does not improve:**

- **The interface:** `TrainCard.jsx` has 24 lines with conditions on the algorithm. A new one needs its menu item, its three groups of state (manual, random and Bayesian), its validation, its part of the request and its form.
- **The training function:** each one still has its own code for the four search strategies. Splitting both `train.py` is outside Phase 2.

## What must not change

- Routes, HTTP statuses, and the keys and texts of the responses.
- The files of an experiment, and the messages, order and content of its commits.
- The names of the MLflow runs, parameters, metrics, tags, artifacts and registered models.
- The format of `pipeline_config.json`, so that saved experiments can still be replayed.
- The metrics of the reference tests of A2, within their tolerance.

The reference experiments of A3 check most of this list for one path of each app. Bugs are fixed in their own PRs, never inside a refactor.

**Tests:** many of them patch names of `api.services`. Patches of attributes, such as `api.services.subprocess.run`, keep working while `api/services.py` imports that module. Patches of names, such as `api.services.start_run`, stop working when the code that uses them moves. Each PR may change only the path of those patches, never the checks, and must list them.

## Order of the work

| Order | Task | Part of the design | Needs first |
|---|---|---|---|
| 1 | B1 | `core/paths.py` and the test of the import rule | - |
| 2 | B2 | `core/versioning.py` | #200, #201 |
| 3 | B3 | `core/tracking.py` | B1 |
| 4 | B4 | `core/progress.py` | - |
| 5 | B5 | `core/pipeline_config.py` | B2 |
| 6 | C1 | `steps/cleaning.py` | Block B |
| 7 | C2 | `steps/encoding.py` | Block B |
| 8 | C3 | `steps/eda.py` | Block B, a test for ED-3 |
| 9 | C4 | `steps/algorithm.py` and `api/algorithms.py` | - |
| 10 | C5 | `apiTimeSeries/algorithms.py` | C4, #189, #192, #194, #208, #210 |
| 11 | C6 | `steps/training.py` | C4, C5 |
| 12 | C7 | `steps/replay.py` | C1 to C6, #203, #204, #209, tests for RP-2, RP-3, RP-4 and RP-9 |
| 13 | D1 | Common validation of the views, in the apps | Block C |
| 14 | D2 | Tests of `apiTimeSeries/train.py` and `data_cleaning_utils.py`, at any moment | - |
| 15 | D3 | Fictitious algorithm in the registry, and the experiments of A3 again | C7 |
| 16 | D4 | Removes the names kept for compatibility, updates `CLAUDE.md`, and closes the phase | All |

If the work is late, D1 is cut first and then C7, as agreed in the plan of the phase. Without C7 the replay stays duplicated, but it can already use `replay_input` of the registry.
