# Security and Quality Audit (16 Dec 2026, final pre-publication run)

| Check | Tool | Result |
|---|---|---|
| Tests | pytest | **156 passed** (project folder). Fresh copy of only the publishable files: **154 passed, 2 skipped** (see below) |
| Lint | Ruff (E, F, I, B, UP) | All checks passed |
| Code security | **Bandit 1.9.4**, run as `python -m bandit -r src app` | **No issues at any severity** (4,915 lines scanned). The `bandit.exe` launcher is blocked by Windows Smart App Control, but running it through Python works. No security setting was changed |
| Code security | Ruff security rules `S` (flake8-bandit) | All checks passed |
| Dependency vulnerabilities | pip-audit 2.10.1 | **No known vulnerabilities**, both in `requirements-dev.txt` (resolved with all sub-dependencies) and in all 52 packages installed in the project environment |
| Secrets | Pattern scan of all publishable files (API keys, AWS keys and signed URLs, GitHub tokens, private keys, passwords) | None found |
| Personal or company information | Scan for the developer's work email, company name, local user paths, OneDrive | None found. The only personal details are the name in `LICENSE` and the GitHub no-reply email in commits, as you chose |
| Risky code | Search for `eval`, `exec`, `subprocess`, `os.system`, `pickle.load` | None. The single `joblib.load` is restricted to files inside `models/` (tested) |
| Workflow files | YAML parse plus review | Valid. CI has read-only permissions; only the update job has `contents: write`, and it uses it only after a successful update. The API key comes only from a secret |
| Dependency integrity | `pip check` | No broken requirements |

## CI security job (runs on GitHub's Linux runners)

`.github/workflows/ci.yml` → job `security`:
- `bandit -r src app` scans **all project source and app code**. Any finding, at any severity,
  fails the build.
- `pip-audit -r requirements-dev.txt` resolves the **actual pinned project dependencies**
  (runtime from `requirements.txt` plus dev tools, with all sub-dependencies) and checks them
  against vulnerability databases.

## The 2 skipped tests in a fresh clone

| Test | Why skipped | Production impact |
|---|---|---|
| `test_explain.py::test_milestone4_model_shap_adds_up_to_prediction` | Needs `models/gradient_boosting.joblib`, the 9-input Milestone 4 model, kept locally for comparison and not committed | None. The production model has its own test, `test_selected_model_shap_adds_up_to_prediction`, which runs everywhere |
| `test_selection.py::test_milestone4_model_and_results_preserved` | Same local-only model; checks that the historical Milestone 4 results were not changed | None. It guards historical files, not app behaviour |

Both run, and pass, in the full local project.

## Findings and fixes made

| # | Finding | Severity | Fix |
|---|---|---|---|
| 1 | Error messages could include the temporary signed download link from data.gov.sg's storage | Low | Logs and errors strip query strings (`ingest.safe_url`); tested |
| 2 | The optional API key would have been sent with every request, including to the storage host serving downloads | Medium (if a key is added) | The key is sent only to `*.data.gov.sg`; tested |
| 3 | The model file path comes from a JSON file; joblib can run code when loading | Low (repository-controlled) | `load_selected()` refuses paths outside `models/`; tested |
| 4 | Streamlit's developer menu and error tracebacks would be visible to visitors | Low | `toolbarMode = "viewer"`, `showErrorDetails = "none"` |
| 5 | Memory with 5 simultaneous visitors reached 2.17 GB (outage risk on free hosting) | Operational | Shared read-only data and no full-table copies: 1.03 GB peak; estimator-only fallback 0.40 GB |
| 6 | A failed or no-change update would still have committed a log entry, and a crash during publishing could leave mixed files | Operational | Failures never touch committed files; separate uncommitted run log; all-or-nothing swap with rollback; tested |

## Not fixed and documented

- **HTML in the app:** pages use `unsafe_allow_html` to style text. All values inserted are fixed
  choices, numbers or official dataset values. There is **no free-text input**, so visitors cannot
  inject content.
- **GitHub Actions versions** are pinned to major tags (`@v4`, `@v5`). Pinning to exact commit
  hashes is stricter. Dependabot can keep them updated once the repository is on GitHub.
- **Map tiles** load from CARTO/OpenStreetMap in the visitor's browser (third-party requests).
