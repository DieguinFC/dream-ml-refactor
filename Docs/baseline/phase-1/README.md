# End of Phase 1

This folder is a frozen snapshot of DREAM ML **at the end of Phase 1** (security base with a safety net: security fixes and tests that pin the behavior Phase 2 will touch, no refactor). It is compared with the end of Phase 0 and with the pre-refactor baseline in the parent folder.

- Commit: `7cf829d` on `develop` (PR #164; tag `v0.2.0`, see #143)
- CI run: [50660723750](https://github.com/DieguinFC/dream-ml-refactor/actions/runs/50660723750), SonarCloud branch `develop`, analysis of 2026-12-20
- Details: [`manifest.json`](manifest.json). Issue: #141

**Do not edit these files**, as for the baseline: add notes to `manifest.json` in a separate PR instead.

**Frozen before the manual verification.** The snapshot was taken on `7cf829d` before the end-to-end check of #140. A code change merged after it is not in these numbers.

## Before and after

| Metric | Baseline (`e02c0bb`, 2026-11-06) | End of Phase 0 (`9b7dab0`, 2026-12-07) | End of Phase 1 (`7cf829d`, 2026-12-20) | Change from Phase 0 |
|---|---:|---:|---:|---:|
| Lines of code (ncloc) | 23,733 | 23,525 | 23,674 | +149 |
| Functions | 937 | 915 | 924 | +9 |
| Cyclomatic complexity | 3,294 | 3,261 | 3,297 | +36 |
| Cognitive complexity | 3,392 | 3,374 | 3,405 | +31 |
| Bugs | 3 | 0 | 0 | 0 |
| Vulnerabilities | 212 | 197 | 0 | −197 |
| Code smells | 223 | 0 | 0 | 0 |
| Security hotspots | 0 | 0 | 0 | 0 |
| Coverage, project (Sonar) | 36.1 % | 40.4 % | 53.7 % | +13.3 pts |
| Coverage, backend (coverage.py, `api` + `apiTimeSeries`) | 47.59 % | 50.28 % | 67.70 % | +17.42 pts |
| Duplicated lines | 23.5 % | 22.6 % | 22.0 % | −0.6 pts |
| Technical debt (sqale_index, min) | 458 | 0 | 0 | 0 |
| Reliability / Security / Maintainability rating | C / E / A | A / E / A | A / A / A | Security E → A |
| Backend tests (including skipped) | 585 (42 skipped) | 660 (42 skipped) | 1,079 (42 skipped) | +419 |
| Quality gate (Sonar way) | – | ERROR (`new_coverage` 61.9 %) | OK | – |
| npm audit (`package-lock.json`) | 47 (2 critical, 34 high) | 9 (2 critical, 1 high) | 10 (3 critical, 0 high) | +1, advisory drift |
| pip-audit (`requirements-base.txt`) | 248 in 7 packages | 169 in 7 packages | 175 in 7 packages | +6, advisory drift |

"–" means the metric was not measured for that analysis.

## What changed and why

- **Vulnerabilities, 197 → 0, security rating E → A.** 157 were fixed in code and 40 were resolved in SonarCloud with a written reason and no code change (issue #139). Of the 40, 6 `python:S2083` are false positives and 34 are accepted: 17 `python:S4502`, 9 `python:S6350`, 6 `python:S6549` and 2 `docker` build-tool findings. The fixes are:
  - Paths: experiment paths are validated against `EXPERIMENTS_DIR` (#83, #88, #103, #104, #107) and the replay paths of `run-pipeline` (#159). Upload file names are checked before they reach DVC and git (#160).
  - Logs: request values no longer inject line breaks into the logs (`python:S5145`, 42 alerts, #161).
  - Requests: state-changing requests from foreign origins are refused (#162).
  - Processes: MLflow and Jupyter listen on loopback and the Jupyter port is validated (#164).
  - Other fixes are in the pull requests #144 to #158.
- **Accepted, not fixed.** The 34 accepted alerts stay in `sonar-issues.json` as `WONTFIX` with their comment. The docker ones remain because the main install does not use a hash-locked requirements file or `--only-binary`; all 33 packages are pinned with `==`.
- **Coverage.** Backend coverage rose 17.42 points with the tests that pin the behavior Phase 2 will touch (contract and characterization tests, 419 more than at the end of Phase 0). Project coverage also counts the frontend, which the Vitest tests cover.
- **Size and complexity.** Code and complexity grew a little (+149 lines, +36 complexity) because the fixes add validation helpers: path resolution, upload names, the origin check and log sanitizing. No refactor happened in this phase.
- **Duplication did not move.** It stays at 22.0 %, far from the 5 % target. It is the main open metric and belongs to the refactor of Phase 2.
- **Quality gate.** Now OK. `new_coverage` is 99.4 % over all of Phase 1, so the failing condition of Phase 0 is gone.
- **Dependencies.** `requirements-base.txt`, `package.json` and `package-lock.json` have **no change** since Phase 0 (`git diff 9b7dab0..7cf829d` is empty), so the rises come only from the advisory databases on 2026-12-21: Django 9 → 15 advisories (6 new CVEs for the pinned 4.2.30), one new `semver` advisory in the frontend, and `vite` moving from high to critical severity. The remaining findings are in `torch`, `transformers`, `mlflow` and `accelerate`, which need major upgrades (see `../dependency-risks.md`).

## Comparability

- **Same scope.** `sonar.sources`, `sonar.tests`, exclusions and the coverage scope (`--source=api,apiTimeSeries`) are unchanged. `.coveragerc` is unchanged. This PR changes one line in `sonar-project.properties`: `sonar.projectVersion=phase-1`.
- **Analyzer drift.** SonarSource added 3 Python rules (311 → 314) on 2026-12-07 at 11:20, after the Phase 0 analysis. The Phase 1 analysis ran under the 314-rule profile and reports no open issue.
- **New code period.** The analysis of this PR's merge commit is the first of version `phase-1`; with the `previous_version` new code period, Phase 2 is measured from there.
- **Audits.** `npm audit --json` was redirected by PowerShell as UTF-16 and re-encoded to UTF-8 without changing its content. `pip-audit` was run in a fresh virtual environment with its latest version.

## Files

The same files as Phase 0, produced the same way.

| File | Content | Produced by |
|---|---|---|
| `sonar-analyses.json`, `sonar-measures.json`, `sonar-measures-by-file.json`, `sonar-issues.json`, `sonar-hotspots.json`, `sonar-quality-config.json` | As in the baseline | `export_sonar.py --branch develop` |
| `sonar-measures-history.json` | Headline metrics of every `develop` analysis since 2026-11-16 | `export_sonar_history.py` (`api/measures/search_history`) |
| `ci-run/` | Coverage and test-result reports of the CI run above | `gh run download 50660723750 -n backend-reports` |
| `pip-audit.json`, `npm-audit.json` | Dependency audits | `pip-audit`, `npm audit` |

```powershell
$env:SONAR_TOKEN = Read-Host "Sonar token"
python Docs\baseline\export_sonar.py --branch develop --out Docs\baseline\phase-1 --expect-revision 7cf829d0fbec53d3bed4c6c08dfc2d4ab7bba2db
python Docs\baseline\phase-1\export_sonar_history.py --branch develop --out Docs\baseline\phase-1\sonar-measures-history.json
gh run download 50660723750 -n backend-reports -D Docs\baseline\phase-1\ci-run
npm audit --json --prefix DREAM-ML-frontend\frontend
pip-audit -r DREAM-ML-backend\GEML\requirements-base.txt --no-deps --disable-pip -f json -o Docs\baseline\phase-1\pip-audit.json
```
