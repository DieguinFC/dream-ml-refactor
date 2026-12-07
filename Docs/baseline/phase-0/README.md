# End of Phase 0

This folder is a frozen snapshot of DREAM ML **at the end of Phase 0** (cleanup, security fixes and dependency patches, no refactor). It is compared with the pre-refactor baseline in the parent folder.

- Commit: `9b7dab0` on `develop` (tag `v0.1.0`, see #119)
- CI run: [47741950928](https://github.com/DieguinFC/dream-ml-refactor/actions/runs/47741950928), SonarCloud branch `develop`, analysis of 2026-12-07
- Details: [`manifest.json`](manifest.json). Issue: #76

**Do not edit these files**, as for the baseline: add notes to `manifest.json` in a separate PR instead.

## Before and after

| Metric | Baseline (`e02c0bb`, 2026-11-06) | Baseline code re-analysed (`a125c7c`, 2026-11-16) | End of Phase 0 (`9b7dab0`, 2026-12-07) | Change from baseline |
|---|---:|---:|---:|---:|
| Lines of code (ncloc) | 23,733 | 23,733 | 23,525 | −208 |
| Functions | 937 | – | 915 | −22 |
| Cyclomatic complexity | 3,294 | 3,294 | 3,261 | −33 |
| Cognitive complexity | 3,392 | 3,392 | 3,374 | −18 |
| Bugs | 3 | 3 | 0 | −3 |
| Vulnerabilities | 212 | 210 | 197 | −15 (−13 fixed, −2 analyzer) |
| Code smells | 223 | 223 | 0 | −223 |
| Security hotspots | 0 | 0 | 0 | 0 |
| Coverage, project (Sonar) | 36.1 % | 36.1 % | 40.4 % | +4.3 pts |
| Coverage, backend (coverage.py, `api` + `apiTimeSeries`) | 47.59 % | – | 50.28 % | +2.69 pts |
| Duplicated lines | 23.5 % | 23.5 % | 22.6 % | −0.9 pts |
| Technical debt (sqale_index, min) | 458 | – | 0 | −458 |
| Reliability / Security / Maintainability rating | C / E / A | – | A / E / A | Reliability C → A |
| Backend tests (passed + skipped) | 585 (42 skipped) | – | 660 (42 skipped) | +75 |
| npm audit (`package-lock.json`) | 47 (2 critical, 34 high) | – | 9 (2 critical, 1 high) | −38 |
| pip-audit (`requirements-base.txt`) | 248 in 7 packages | – | 169 in 7 packages | −79 |

The middle column is the baseline code analysed again on `develop` before any change; "–" means the metric is not in Sonar's history for that analysis or was not measured. Where it differs from the baseline, the difference comes from SonarCloud, not from the code.

## What changed and why

- **Code smells, 223 → 0.** 219 were `javascript:S7773` (global parse functions instead of the `Number` ones) in `TSTrainCard.jsx` and `TrainCard.jsx`, fixed by #82. Three were `javascript:S6671` (reject with an `Error`), fixed by #80, and one was `python:S6709` (unseeded random search), fixed by #81. All are marked `FIXED` in `sonar-issues.json`; the files still exist.
- **Bugs, 3 → 0.** `python:S1763` (unreachable time-series EDA code), fixed by #56, and `javascript:S9383` (floating promises) in `TSUploadCsvCard.jsx` and `PipelineConfigCard.jsx`, fixed by #80.
- **Vulnerabilities, 212 → 197.** 13 were fixed: HTTP methods on read-only views (`python:S3752`, 3) and CSRF (`python:S4502`, 2) by #52, clear-text HTTP in the MLflow URL (`python:S5332`, 2) by #51, the hard-coded Django secret key (`secrets:S6687`) by #49, `noopener` (`javascript:S5148`) by #50, and unpinned build tools in the backend `dockerfile` (`docker:S8541`, `docker:S8544`, 4) by #88. The other 2 are the duplicated `python:S5332` reports that SonarCloud stopped raising on unchanged code (see the baseline `manifest.json`, `later_observations`). The 197 left are security issues outside Phase 0's scope; the security rating stays E.
- **Coverage.** Backend coverage rose with the tests added by the Phase 0 fixes. Project coverage also counts frontend lines covered by the Vitest tests added in task 0.39, which the baseline could not report, so compare the backend row for like-for-like numbers.
- **Dependencies.** Django and requests were patched (#96), frontend packages updated (#91, #95), and unused packages removed (#97, #95). The remaining pip-audit findings are in `torch`, `transformers`, `mlflow` and `accelerate`, which need major upgrades (see `../dependency-risks.md`), plus a new advisory for `svglib`. Audits reflect the advisory databases on 2026-12-07.

## Comparability

- **Same scope.** `sonar.sources`, `sonar.tests`, exclusions and the coverage scope (`--source=api,apiTimeSeries`) are unchanged. The only Sonar setting added since the baseline is `sonar.javascript.lcov.reportPaths` (task 0.39). `.coveragerc` is unchanged.
- **Analyzer drift.** SonarSource updated the Python and JavaScript profiles on 2026-11-10 (after the baseline) and again on 2026-12-04 (Python 303 → 311 rules, JavaScript 249 → 257). The analysis above ran under the 2026-12-04 profiles. The last analysis before that update (2026-12-04 04:50) and the first after it (2026-12-05 03:26) have the same bugs, vulnerabilities, code smells and hotspots (`sonar-measures-history.json`), so the latest update changed no issue count.
- **New code period.** This PR sets `sonar.projectVersion=phase-0`. The analysis of its merge commit is the first of version `phase-0`; with the `previous_version` new code period, Phase 1 is measured from there. The quality gate of the exported analysis fails only on `new_coverage`: 61.9 % against 80 %, measured over all of Phase 0. Since #108, pushes to `develop` report it without blocking.

## Files

The same files as the baseline, produced the same way, plus `sonar-measures-history.json`.

| File | Content | Produced by |
|---|---|---|
| `sonar-analyses.json`, `sonar-measures.json`, `sonar-measures-by-file.json`, `sonar-issues.json`, `sonar-hotspots.json`, `sonar-quality-config.json` | As in the baseline | `export_sonar.py --branch develop` |
| `sonar-measures-history.json` | Headline metrics of every `develop` analysis since 2026-11-16 | `export_sonar_history.py` (`api/measures/search_history`) |
| `ci-run/` | Coverage and test-result reports of the CI run above | `gh run download 47741950928 -n backend-reports` |
| `pip-audit.json`, `npm-audit.json` | Dependency audits | `pip-audit` 2.10.1, `npm audit` (npm 10.8.2) |

```powershell
$env:SONAR_TOKEN = Read-Host "Sonar token"
python Docs\baseline\export_sonar.py --branch develop --out Docs\baseline\phase-0 --expect-revision 9b7dab00f2f262e16364457e6be92ef19c7e3ded
python Docs\baseline\phase-0\export_sonar_history.py --branch develop --out Docs\baseline\phase-0\sonar-measures-history.json
gh run download 47741950928 -n backend-reports -D Docs\baseline\phase-0\ci-run
```

The audits were run as in the baseline README, with `Docs\baseline\phase-0` as the output folder.
