# Dependency risks (Phase 0, task 0.27)

Every known vulnerability in the backend and frontend dependencies, with what Phase 0 does about it: fixed in a later task (0.28 to 0.31) or accepted, with the reason. This file is new; the frozen audits beside it (`pip-audit.json`, `npm-audit.json`, from 2026-11-13) are unchanged.

## Sources

Audits run on 2026-12-01 against `develop` at `ba1091e`:

| Audit | Input | Result |
| --- | --- | --- |
| `pip-audit` 2.10.1 | `requirements-base.txt`, `--no-deps` | 249 advisories in 8 packages |
| `pip-audit` 2.10.1 | Every package the backend image installs (243, from the CI image build of PR #88) | 253 advisories in 10 packages |
| `pip-audit` 2.10.1 | `requirements-dev.txt`, `--no-deps` | 2 advisories in 1 package |
| `npm audit` (npm 10.8.2) | `DREAM-ML-frontend/frontend/package-lock.json` | 53 packages: 4 critical, 34 high, 12 moderate, 3 low |

pip-audit lists one advisory per database (PyPI and OSV), so the counts below are unique CVEs or GHSA ids. The image audit adds the transitive packages that the `--no-deps` audit of the baseline did not see.

SonarCloud reported 277 dependency risks, but its list needs a paid plan to export and was not saved in the baseline. Its risks come from the same advisory databases over the same packages, so the image audit, which covers every installed package, stands in for it.

## Backend (Python)

| Package | Version | Where | Advisories | Examples | Decision | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| django | 4.2.7 | requirements-base | 46 | CVE-2024-24680, CVE-2024-27351, CVE-2024-38875 (+43 more) | Fixed in 0.30 (38 of 46); accepted (8) | 0.30 moves to 4.2.30, which fixes 38 of the 46 advisories. The other 8 are fixed only in 5.x (CVE-2026-15307, CVE-2026-15830, CVE-2026-48587, CVE-2026-48588, CVE-2026-53877, CVE-2026-53878, CVE-2026-6873, CVE-2026-8404); Django 5.2 is out of this phase. Since 0.24 the API listens only on 127.0.0.1. |
| mlflow | 2.13.2 | requirements-base | 42 | CVE-2024-27134, CVE-2024-37052, CVE-2024-37053 (+39 more) | Accepted | Fixing every advisory needs MLflow 3.17.2 (a major upgrade), and 26 have no fixed version. MLflow 3 changes the tracking server and stored runs; it does not fit Phase 0. Since 0.24 MLflow listens only on 127.0.0.1. |
| transformers | 4.37.0 | requirements-base | 27 | CVE-2024-11392, CVE-2024-11393, CVE-2024-11394 (+24 more) | Accepted | Fixing every advisory needs transformers 5.10.0 (a major upgrade), and 9 have no fixed version. The upgrade can change PatchTSMixer results; it does not fit Phase 0. |
| torch | 2.0.1 | requirements-base | 23 | CVE-2024-31580, CVE-2024-31583, CVE-2024-31584 (+20 more) | Accepted | Fixing every advisory needs torch 2.13.0, eleven minor versions up, and 5 have no fixed version. The upgrade can change training results and saved models (PatchTSMixer); it does not fit Phase 0. |
| requests | 2.32.3 | requirements-base | 2 | CVE-2024-47081, CVE-2026-25645 | Fixed in 0.30 | 0.30 moves to 2.34.2; every advisory is fixed from 2.33.0. |
| setuptools | 79.0.1 | requirements-base | 2 | CVE-2026-59890, GHSA-xmj3-9gf7-h52w | Accepted | The fix needs 83.0.0 or later; 79.0.1 is pinned on purpose because MLflow 2.13 needs `pkg_resources`. Used only at build time. |
| accelerate | 0.21.0 | requirements-base | 1 | CVE-2026-69112 | Accepted | No fixed version is published. Pinned with transformers and torch. |
| svglib | 1.5.1 | requirements-base | 1 | CVE-2026-132275 | Accepted | The fix is in 2.3.1, a major upgrade. It only converts the bundled logo SVG (`api/utils.py`), never user input. |
| protobuf | 4.25.9 | transitive | 1 | CVE-2026-0994 | Accepted | Transitive, pinned by TensorFlow 2.19; the fix needs protobuf 5.29.6 or 6.x. |
| pyarrow | 15.0.2 | transitive | 2 | CVE-2024-52338, CVE-2026-25087 | Accepted | Transitive (MLflow, ydata-profiling); the fix needs 17.0.0 or later, which those pins do not allow. |
| diskcache | 5.6.3 | transitive | 1 | CVE-2025-69872 | Accepted | Transitive (DVC); no fixed version is published. Used only for DVC's local cache. |
| pytest | 8.3.4 | requirements-dev | 1 | CVE-2025-71176 | Fixed in 0.30 if the plugins allow it; else accepted | 0.30 moves to 9.0.3 only if `pytest-django` 4.9.0 and `pytest-asyncio` 0.21.0 support it. Development only; not in the image. |

## Frontend (npm)

Compared with the baseline audit, 6 packages are new (`@vitest/coverage-v8`, `@vitest/mocker`, `glob`, `test-exclude`, `tinypool`, `vitest`): they come from the Vitest setup added in Phase -1. None of the baseline packages is gone yet.

| Package | Severity | Direct | Vulnerable range | Advisories | Decision | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| `form-data` | critical |  | `4.0.0 - 4.0.5` | GHSA-fjxv-7rqg-78g4, GHSA-hmw2-7cc7-3qxx | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `tar` | critical |  | `<=7.5.20` | GHSA-34x7-hfp2-rc4v, GHSA-8qq5-rm4j-mr97, GHSA-83g3-92jg-28cx (+9 more) | Fixed in 0.29 | No fix without replacing the PDF viewer; 0.29 shows the manual in the browser's PDF viewer instead. |
| `tinypool` | critical |  | `<=2.1.1` | GHSA-5gmw-xhrv-c9v3, GHSA-85c8-ppgw-ccpr | Accepted | Test tooling added in Phase -1 (development only, not in the build). The fix needs Vitest 4 / coverage-v8 5, a major upgrade. |
| `vitest` | critical | yes | `0.0.95 - 4.1.10` | GHSA-82fw-gwwq-j7x9 | Accepted | Test tooling added in Phase -1 (development only, not in the build). The fix needs Vitest 4 / coverage-v8 5, a major upgrade. |
| `@mapbox/node-pre-gyp` | high |  | `<=1.0.11` | via `tar` | Fixed in 0.29 | No fix without replacing the PDF viewer; 0.29 shows the manual in the browser's PDF viewer instead. |
| `@react-pdf-viewer/attachment` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/bookmark` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/core` | high | yes | `*` | via `pdfjs-dist` | Fixed in 0.29 | No fix without replacing the PDF viewer; 0.29 shows the manual in the browser's PDF viewer instead. |
| `@react-pdf-viewer/default-layout` | high | yes | `*` | via `@react-pdf-viewer/attachment`, `@react-pdf-viewer/bookmark`, `@react-pdf-viewer/core`, `@react-pdf-viewer/thumbnail`, `@react-pdf-viewer/toolbar` | Fixed in 0.29 | No fix without replacing the PDF viewer; 0.29 shows the manual in the browser's PDF viewer instead. |
| `@react-pdf-viewer/full-screen` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/get-file` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/open` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/page-navigation` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/print` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/properties` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/rotate` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/scroll-mode` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/search` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/selection-mode` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/theme` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/thumbnail` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/toolbar` | high |  | `*` | via `@react-pdf-viewer/core`, `@react-pdf-viewer/full-screen`, `@react-pdf-viewer/get-file`, `@react-pdf-viewer/open`, `@react-pdf-viewer/page-navigation`, `@react-pdf-viewer/print`, `@react-pdf-viewer/properties`, `@react-pdf-viewer/rotate`, `@react-pdf-viewer/scroll-mode`, `@react-pdf-viewer/search`, `@react-pdf-viewer/selection-mode`, `@react-pdf-viewer/theme`, `@react-pdf-viewer/zoom` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `@react-pdf-viewer/zoom` | high |  | `*` | via `@react-pdf-viewer/core` | Fixed in 0.28 or 0.29 | Pulled in by `@react-pdf-viewer/core`; removed with it in 0.29 if `npm audit fix` leaves it. |
| `axios` | high | yes | `1.0.0 - 1.19.0` | GHSA-jr5f-v2jv-69x6, GHSA-4hjh-wcwx-xvwj, GHSA-3p68-rc4w-qgx5 (+30 more) | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `brace-expansion` | high |  | `<=1.1.20` | GHSA-v6h2-p8h4-qcjw, GHSA-f886-m6hf-6m8v, GHSA-3jxr-9vmj-r5cp (+5 more) | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `browserslist` | high |  | `<=4.28.6` | GHSA-c83g-rgw3-j3cx, GHSA-73wf-gq98-2v4g | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `canvas` | high |  | `2.8.0 - 2.11.2` | via `@mapbox/node-pre-gyp` | Fixed in 0.29 | No fix without replacing the PDF viewer; 0.29 shows the manual in the browser's PDF viewer instead. |
| `flatted` | high |  | `<=3.4.1` | GHSA-25h7-pfq9-p65f, GHSA-rf6f-7fwh-wjgh | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `js-yaml` | high |  | `4.0.0 - 4.3.1` | GHSA-mh29-5h37-fv8m, GHSA-h67p-54hq-rp68, GHSA-52cp-r559-cp3m (+2 more) | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `minimatch` | high |  | `<=3.1.3 || 7.0.0 - 11.0.0` | GHSA-3ppc-4f35-3m26, GHSA-7r86-cg39-jmmj, GHSA-23c5-xmqv-rm74 (+1 more) | Fixed in 0.28; accepted for the Vitest path | `npm audit fix` updates the copies it can; the one under `@vitest/coverage-v8` needs its major upgrade (development only). |
| `nanoid` | high |  | `<=3.3.17` | GHSA-28wg-ghj8-5hjv, GHSA-2v37-7h3g-55p8, GHSA-xwg4-73v4-xw9w | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `pdfjs-dist` | high | yes | `<=4.7.76` | GHSA-wgrm-67xf-hhpq | Fixed in 0.29 | No fix without replacing the PDF viewer; 0.29 shows the manual in the browser's PDF viewer instead. |
| `postcss` | high |  | `<=8.5.22` | GHSA-qx2v-qp2m-jg93, GHSA-6g55-p6wh-862q, GHSA-fxqj-rqcc-2cmp (+1 more) | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `rollup` | high |  | `4.0.0 - 4.58.0` | GHSA-mw96-cpmx-2vgc | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `socket.io-parser` | high |  | `4.0.0 - 4.2.6` | GHSA-677m-j7p3-52f9, GHSA-2m8v-j782-fhvr | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `source-map-js` | high |  | `1.0.0 - 1.2.1` | GHSA-68fv-2mgg-jv7q | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `vite` | high | yes | `<=6.4.3` | GHSA-x574-m823-4x7w, GHSA-356w-63v5-8wf4, GHSA-859w-5945-r5v3 (+13 more) | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `ws` | high |  | `8.0.0 - 8.20.1` | GHSA-58qx-3vcg-4xpx, GHSA-96hv-2xvq-fx4p | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `@babel/helpers` | moderate |  | `<7.26.10` | GHSA-968p-4wvh-cqc8 | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `@babel/runtime` | moderate |  | `<7.26.10` | GHSA-968p-4wvh-cqc8 | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `@humanfs/node` | moderate |  | `<0.16.8` | GHSA-p498-v437-472g | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `@vitest/coverage-v8` | moderate | yes | `2.0.0-beta.1 - 4.1.10` | via `test-exclude`, `vitest` | Accepted | Test tooling added in Phase -1 (development only, not in the build). The fix needs Vitest 4 / coverage-v8 5, a major upgrade. |
| `@vitest/mocker` | moderate |  | `<=4.1.11` | GHSA-82fw-gwwq-j7x9, GHSA-qxg6-89mg-rqv8 | Accepted | Test tooling added in Phase -1 (development only, not in the build). The fix needs Vitest 4 / coverage-v8 5, a major upgrade. |
| `ajv` | moderate |  | `<6.14.0` | GHSA-2g4f-4pwh-qvx6 | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `engine.io-client` | moderate |  | `0.7.0 || 0.7.8 - 0.7.9 || 6.0.0 - 6.6.4` | via `ws` | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `esbuild` | moderate |  | `<=0.24.2` | GHSA-67mh-4wv8-2f99 | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `follow-redirects` | moderate |  | `<=1.15.11` | GHSA-r4q5-vmmm-2653 | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `glob` | moderate |  | `9.0.0 - 13.0.7` | GHSA-3g3m-2fjr-6pw4 | Accepted | Test tooling added in Phase -1 (development only, not in the build). The fix needs Vitest 4 / coverage-v8 5, a major upgrade. |
| `test-exclude` | moderate |  | `>=7.0.0` | via `glob`, `minimatch` | Accepted | Test tooling added in Phase -1 (development only, not in the build). The fix needs Vitest 4 / coverage-v8 5, a major upgrade. |
| `yaml` | moderate |  | `1.0.0 - 1.10.2` | GHSA-48c2-rrv3-qjmp | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `@babel/core` | low |  | `<=7.29.0` | GHSA-4x5r-pxfx-6jf8 | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `@eslint/plugin-kit` | low |  | `<0.3.4` | GHSA-xffm-g5w8-qvg7 | Fixed in 0.28 | `npm audit fix` without `--force`. |
| `eslint` | low | yes | `9.10.0 - 9.26.0` | via `@eslint/plugin-kit` | Fixed in 0.28 | `npm audit fix` without `--force`. |

## Summary

| Decision | Python packages | npm packages |
| --- | --- | --- |
| Accepted | django (8 advisories), mlflow, transformers, torch, setuptools, accelerate, svglib, protobuf, pyarrow, diskcache | 6 |
| Fixed in 0.28 |  | 24 |
| Fixed in 0.28 or 0.29 |  | 16 |
| Fixed in 0.28; accepted for the Vitest path |  | 1 |
| Fixed in 0.29 |  | 6 |
| Fixed in 0.30 | django (38 advisories), requests, pytest (if possible) |  |

0.31 removes `scikit-optimize`, which has no advisory; it is listed in the plan for maintenance, not for risk.

## Reproduce

```powershell
# Frontend
cd DREAM-ML-frontend/frontend
npm audit --json
# Backend, in a throwaway virtual environment
python -m venv $env:TEMP\auditenv
& $env:TEMP\auditenv\Scripts\python.exe -m pip install pip-audit
& $env:TEMP\auditenv\Scripts\pip-audit.exe -r DREAM-ML-backend/GEML/requirements-base.txt --no-deps --disable-pip -f json
& $env:TEMP\auditenv\Scripts\pip-audit.exe -r DREAM-ML-backend/GEML/requirements-dev.txt --no-deps --disable-pip -f json
```

For the image audit, take the `Successfully installed` line of the backend image build in the CI log, turn each `name-version` into `name==version`, and run `pip-audit -r <that file> --no-deps --disable-pip`. Results change as the advisory databases grow.
