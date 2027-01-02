# ADR 0002: Target architecture of the backend

- Status: Accepted
- Date: 2027-01-02
- Issue: #207

## Context

The classification app (`api`) and the time-series app (`apiTimeSeries`) have five workflow functions that are 83 % to 93 % equal. Each one mixes files, DVC, Git, MLflow, progress and the rules of its app, so fixes reach only one app, and adding an algorithm means editing the common workflow.

The thesis measures duplication, coverage and an extensibility case before and after the refactor. At the same time, the frontend, the saved experiments and the replay depend on the current responses, files, commits and names, and the code must be finished by 2027-01-15.

## Decision

Split the backend in three layers, and choose algorithms from a registry. The details are in [architecture.md](../refactor/architecture.md).

1. **`api/core/`** has the infrastructure: paths, DVC and Git, MLflow and energy, progress, and `pipeline_config.json`.
2. **`api/steps/`** has one copy of each step: cleaning, encoding, EDA, training and replay. The differences between the apps arrive as arguments.
3. **Each app** keeps its views, its options, its training functions and its registry of algorithms in `algorithms.py`.
4. **Imports go one way:** apps, then `steps`, then `core`. A test checks it.
5. **An algorithm is one entry** of the registry: its key, the name of its step, its training function, how to replay it, and an optional check before the run.
6. **Outside behavior does not change.** Bugs are fixed in their own PRs, before the code that has them is unified.

## Alternatives considered

| Alternative | Why it was not chosen |
|---|---|
| Everything in `api/core/`, without `api/steps/` | One folder less, but infrastructure and workflow would be mixed again, which is the current problem |
| A new package outside both apps, such as `core/` | Cleaner names, but CI only measures the coverage of `api` and `apiTimeSeries`, so it would need changes in CI. It can be moved later, because only the imports would change |
| Base classes with one subclass for each app | The services have no state. Inheritance would spread one workflow over several classes |
| One registry for both apps | `xgboost` exists in both with other options and another data split, and each app must refuse the algorithms of the other |
| Automatic discovery of algorithms (plugins) | More code and harder to follow, for seven algorithms that live in this repository |
| Merging both apps | It would change routes and the frontend, and the apps have real differences |
| Splitting both `train.py` in this phase | They have almost 9,000 lines, and the deadline does not allow it. The registry makes it possible to do it later, one algorithm at a time |

## Consequences

- A fix in a common step reaches both apps.
- Adding a classification algorithm needs its training function and one entry in the backend. The interface still needs its own changes.
- `core` can be tested with real Git and DVC, without mocks of the whole workflow.
- Time series still depends on the package `api`, but only on `core` and `steps`, and not on the services of classification.
- While the refactor lasts, `services.py` keeps the old names so that views and tests work. D4a removes them.
- Some tests need another path in their patches. Each PR lists them.
- If blocks B or C show that a part of this design does not work, this ADR is updated in the PR that finds it.
