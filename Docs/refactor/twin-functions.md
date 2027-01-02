# Twin functions of both backend apps

Issue: #206 (task A4). Written against commit `ad9a6fa`.

`api/services.py` (classification) and `apiTimeSeries/services.py` (time series) have five workflow functions with the same name and almost the same code. This document lists every difference between them and what the unified code must do with each one. It is the input for blocks B and C of Phase 2.

| Function | Lines (`api` / `apiTimeSeries`) | Equal lines | Unified in |
|---|---|---|---|
| `upload_and_clean_csv_logic` | 271 / 269 | 93 % | C1 |
| `encode_csv_logic` | 209 / 229 | 83 % | C2 |
| `generate_eda_logic` | 231 / 193 | 84 % | C3 |
| `train_model_logic` | 130 / 133 | 86 % | C6, with the registries of C4 and C5 |
| `run_pipeline_logic` | 290 / 308 | 83 % | C7 |

## How to read the tables

- **Intentional:** the apps need the difference. The unified code keeps it.
- **Accidental:** the behavior is the same, or nobody can see the difference. The unified code keeps one version.
- **Bug:** one of the apps is wrong. It is fixed in its own issue, before the unification.
- **Visible:** what somebody can see from outside. It can be the response, the commits of the experiment, MLflow, `pipeline_config.json` (config) or the generated files.
- **Test:** the test that would fail if the difference were lost. "Reference" is `test_experiment_matches_the_reference`, which exists for each app and compares the config, the commits and the MLflow runs.

The tables have 32 differences: 20 intentional, 7 accidental and 5 bugs.

The bugs were found by reading the code, unless their issue says otherwise.

Two differences appear in all five functions and are not repeated. Both are accidental:

- Time series has methods of service classes, and classification has plain functions. The classes have no state. The unified code uses functions, and the classes stay as thin wrappers while views and tests use them.
- Docstrings, comments and log messages are different.

## Cleaning: `upload_and_clean_csv_logic`

| Id | Classification | Time series | Class | Visible | Test | Unified code |
|---|---|---|---|---|---|---|
| CL-1 | Four options: `eliminar_duplicados`, `filtrar_outliers`, `relleno_valores_numericos`, `valor_imputacion` | One option: `optional_methods` | Intentional | Config, MLflow | Reference (both) | Receives the options of each app and records them with their current names |
| CL-2 | `valor_imputacion` is logged only when the filling method is `valor` | No equivalent | Intentional | MLflow | `test_imputation_value_logging_conditional` | Each app says which options are logged |
| CL-3 | `limpiar_datos` of `api/data_cleaning.py` | `limpiar_datos` of `data_cleaning_utils.py` | Intentional | Files, config | Reference (both) | Receives the cleaning function |
| CL-4 | The commit of the raw file has only its `.dvc` | It also has `.dvc/config` and `raw/.gitignore` | Bug, #200 | Commits | Reference (both) | Does what time series does |
| CL-5 | The commit of the clean file has only its `.dvc`; `processed/.gitignore` is committed later, by the encoding | It also has `processed/.gitignore` and `.dvc/config` | Bug, #200 (decision 1) | Commits | Reference (both) | Does what time series does |
| CL-6 | The commit of the config has only its `.dvc` | It also adds `.dvc/config`, which has no changes by then | Accidental | No | - | Does not add it |
| CL-7 | `pd.read_csv` without `encoding` | `encoding='utf-8'`, which is the pandas default | Accidental | No | - | Keeps one |
| CL-8 | - | Two `print` calls | Accidental | No | - | Removes them |

## Encoding: `encode_csv_logic`

| Id | Classification | Time series | Class | Visible | Test | Unified code |
|---|---|---|---|---|---|---|
| EN-1 | - | `lag_periods`, `lag_nan_handling` and `date_column` | Intentional | Config, MLflow | Reference (time series), `test_encode_csv_passes_the_lag_and_date_options` | Receives them as options of the app |
| EN-2 | `codificar_datos` | `encode_data` | Intentional | Files | Reference (both) | Receives the encoding function |
| EN-3 | - | Refuses to drop rows when that leaves gaps in the dates, before MLflow and DVC | Intentional | Response (400) | `test_drop_with_a_missing_value_in_the_middle_answers_400_and_can_be_retried` | Calls an optional check of the app before the run starts |
| EN-4 | - | After that refusal, removes the file if it was new (`upload_is_new`) | Intentional | Files | `test_a_corrected_file_with_the_same_name_replaces_the_refused_one`, `test_a_refusal_keeps_a_file_that_was_already_in_the_experiment` | Keeps it. #201 changes this part, so review it after that fix |
| EN-5 | Refuses an empty `input_features` | Accepts an empty list, for univariate models | Intentional, see decision 2 | No: the view and the replay refuse it first | `test_encode_csv_empty_input_features` (`api`), `test_empty_input_features` (time series) | Keeps the rule as an option of the app |
| EN-6 | Logs `input_features` as received | Also logs `is_univariate`, and `[]_univariate_mode` for an empty list | Intentional | MLflow | Reference (time series), only with features | Same as EN-5 |

## EDA: `generate_eda_logic`

| Id | Classification | Time series | Class | Visible | Test | Unified code |
|---|---|---|---|---|---|---|
| ED-1 | Two reports: ydata-profiling and Sweetviz | Only ydata-profiling | Intentional | Response, commits, MLflow, config, files | Reference (both), `test_first_run_commits_reports_then_config`, `test_first_run_commits_report_then_config` | Each app gives its list of reports, and the same code versions and logs all of them |
| ED-2 | Restores the NumPy error state that Sweetviz changes | Not needed without Sweetviz | Intentional | Later trainings of the process | `test_eda_leaves_the_numpy_error_state_as_it_found_it`, `test_numpy_error_state_is_restored_when_sweetviz_fails` | Goes inside the function that makes the Sweetviz report |
| ED-3 | - | `tsmode: True` | Intentional | Files | **None** | Receives the profiling options of the app |

## Training: `train_model_logic`

| Id | Classification | Time series | Class | Visible | Test | Unified code |
|---|---|---|---|---|---|---|
| TR-1 | `logistic`, `mlp`, `xgboost` | `xgboost`, `arima`, `lstm`, `patchtsmixer` | Intentional | Response, MLflow, config | `test_train_model_unsupported_algorithm`, `test_train_model_logic_unsupported_algorithm`, reference metrics of A2 | Takes the algorithms from the registry of each app |
| TR-2 | Checks the Bayesian trials before the run starts: 400, and nothing is left | Checks them inside the run: 500, after committing the dataset | Bug, #208 | Response, commits, MLflow | `test_unusable_trials_answer_400_and_leave_nothing` (`api`); **none** in time series | The registry entry gives an optional check that runs before the run starts |
| TR-3 | `pd.read_csv` without `encoding` | `encoding='utf-8'` | Accidental | No | - | Keeps one |

`xgboost` is in both apps, but with another training function, other options and another data split. They are two entries of two registries, not one shared algorithm.

## Replay: `run_pipeline_logic`

| Id | Classification | Time series | Class | Visible | Test | Unified code |
|---|---|---|---|---|---|---|
| RP-1 | Reads the four cleaning options, with defaults | Reads `optional_methods`, without a default | Intentional | Config, files | `test_replay_runs_cleaning_eda_encoding_and_training` (both) | Each app turns its recorded step into the options of CL-1 |
| RP-2 | - | Reads the lag and date options of the encoding | Intentional | Config, files | **None** with lags: the example config has `lag_periods` 0 | Each app turns its recorded step into the options of EN-1 |
| RP-3 | Passes the hyperparameters as `params`, with the names that the training reads | Passes them as `manual_params`, and uses `params` when there are none (LSTM) | Intentional | Config, MLflow | `test_replay_trains_with_the_recorded_hyperparameters` (`api`), `test_replay_trains_with_the_recorded_options` (PatchTSMixer); **none** for ARIMA, XGBoost and LSTM | The registry entry turns a recorded step into the input of its training |
| RP-4 | Search options in `random_search` and `bayesian_search` | In `random_search`, `grid_search`, `hyperparameter_search` and `bayesian_config`, depending on the algorithm | Intentional: saved experiments have these formats | Config | **None**: no test replays a search | Same as RP-3. The saved formats do not change |
| RP-5 | - | Passes `date_col_name`, `forecast_horizon` and `optimization_metric` | Intentional | Config | `test_replay_trains_with_the_recorded_options`, only the first two | Same as RP-3 |
| RP-6 | - | Passes `patchtsmixer_channels` | Intentional | Config | `test_replay_trains_with_the_recorded_options` | Same as RP-3 |
| RP-7 | Passes the recorded `split_ratios` | Only for PatchTSMixer | Bug, #204 | Config, metrics | `test_replay_trains_with_the_recorded_options` (PatchTSMixer); **none** for the rest | Always passes it when it is recorded |
| RP-8 | Nothing is lost | Does not pass the `sequence_length` and the early stopping of LSTM, nor the optimization metric of ARIMA | Bug, #209 | Config, metrics | **None** | Same as RP-3 |
| RP-9 | Gets the algorithm from the name of the step | Reads `algorithm` first, because the step of LSTM is called `train_model` | Intentional | Response | PatchTSMixer replay; **none** for LSTM | One function that reads `algorithm` and then the name of the step |
| RP-10 | Passes `model_name` only if it is recorded | Passes `None` if it is not, which replaces the default of the training | Accidental: ARIMA, XGBoost and LSTM always record it | No | - | Does what classification does |
| RP-11 | Passes `use_grid_search` and `problem_type`, which the training reads | Passes them too, but no training reads them | Accidental | No | - | Only classification passes them |
| RP-12 | Calls the EDA with `run_id`, or `None` | With `run_id`, or an empty text | Accidental: the EDA does not use it | No | - | Keeps one |

## Bugs

| Bug | Affects | Issue | Before |
|---|---|---|---|
| The DVC remote is not committed (CL-4) | Classification | #200 | B2 |
| A file with a repeated name is ignored, in cleaning and encoding | Both | #201 | B2 |
| The replay trains the first model and not the last | Both | #203 | C7 |
| The replay ignores the recorded split (RP-7) | Time series | #204 | C7 |
| A wrong Bayesian search answers 500 and leaves the dataset committed (TR-2) | Time series | #208 | C6 |
| The replay loses options of LSTM and ARIMA (RP-8) | Time series | #209 | C7 |
| LSTM leaves the MLflow run of the step, and its model is not versioned | Time series | #210 | C6 |

The last one is not a difference between the twins. It is inside `train_lstm_model`, but it breaks what `train_model_logic` expects from every algorithm, so the registry cannot be built on it.

## The same in both apps, and worth knowing

These are not differences. The unified code would inherit them, so each one needs a decision in the task that moves it.

- **Progress (B4):** the cleaning sends 20 % to the group `progreso`, which nobody joins. The other percentages go to `progreso_group`, but the consumer only forwards `step` and `status`, so the browser receives two nulls.
- **Errors (C6):** any error inside the training run becomes a `RuntimeError`, which the view answers with 500.
- **Default algorithm (C6):** without `algorithm`, both use `logistic`, which time series does not support. `test_train_model_logic_missing_algorithm_defaults_to_logistic` covers it.
- **Config after training (B5):** the training adds its step to the config but does not commit it. The replay tests of both apps describe this on purpose.
- **Cleaning report (B3):** it is logged twice in MLflow, to the same place.
- **Replay (C7):** it takes the first step as the cleaning, uses the first encoding, and always makes the EDA of the clean file, even if the recorded one was of the encoded file.
- **Replay without a search strategy (C7):** both use `none`, which every time-series training that reads it refuses. `test_replay_without_a_declared_search_strategy_fails_in_training` covers it.

## What can be shared

| Part | Today | Task |
|---|---|---|
| Names of folders and files of an experiment, and the path of the MLflow database | Built by hand in each function | B1 |
| `dvc add`, `git add`, `git commit` and `dvc push` of a file, with their error messages | Repeated for each file; `_commit_if_staged` exists twice | B2 |
| Finding the MLflow experiment, starting the run, logging datasets, and measuring energy | Repeated in every function | B3 |
| Progress messages | `channel_layer` in the cleaning, `send_progress_update` in the replay | B4 |
| Adding a step to `pipeline_config.json`, and versioning it | Repeated in cleaning, EDA and encoding, and another version in each `train.py` | B5 |
| Saving the upload and the steps around the cleaning | Two copies | C1 |
| Saving the upload, checking the columns and the steps around the encoding | Two copies, except `publish_encoded_dataset`, already shared | C2 |
| Choosing the file, and versioning and logging the reports | Two copies, except `processed_csv_for_eda`, already shared | C3 |
| List of algorithms, their checks and how to replay them | `if` / `elif` branches | C4, C5 |
| Saving the dataset, versioning the model and logging the metrics | Two copies | C6 |
| New experiment, `dvc get`, order of the steps and PDF summary | Two copies, with three identical classes that imitate an upload in each one | C7 |

## Visible differences without a test

They need a test before the task that moves them:

| Difference | Test to add | Task |
|---|---|---|
| ED-3, `tsmode` | The time-series report is made with `tsmode`, and the classification one without it | C3 |
| RP-2, lags | Replay of an encoding with lags | C7 |
| RP-3 and RP-9, LSTM | Replay of an LSTM training | C7, with the fix of #209 |
| RP-3, ARIMA and XGBoost | Replay with hyperparameters that are not the defaults | C7, with the fix of #204 |
| RP-4, searches | Replay of a random and a Bayesian search in each app, and of a grid search in ARIMA and LSTM | C7 |
| TR-2 and RP-8 | In their issues | #208, #209 |

## Decisions of the author

1. **CL-5:** without an encoding, `processed/.gitignore` is never committed in classification. It was added to #200, because it is the same commit problem in the same function.
2. **EN-5:** the time-series encoding accepts an empty `input_features`, but its view and its replay refuse it, so nobody can use it. It stays as it is in this phase, because allowing it is a feature and removing it changes a test.
