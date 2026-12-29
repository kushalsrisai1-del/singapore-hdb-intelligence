# Deployment Architecture and Readiness (Milestone 7)

**Status (23 Dec 2026):** live at
[sg-hdb-intelligence.streamlit.app](https://sg-hdb-intelligence.streamlit.app), deployed from the
public GitHub repository. CI runs on every push. The monthly data update workflow is **disabled**
until it is approved for production use.

## 1. Architecture (all free)

```mermaid
flowchart LR
    subgraph gov["data.gov.sg (official open data)"]
        A["HDB resale prices (5 datasets)\nHDB Resale Price Index\nURA planning areas"]
    end
    subgraph gh["GitHub repository (public)"]
        B["Code, tests, docs"]
        C["Processed data (Parquet)\nselected model (.joblib)\nreports"]
        D["Actions: CI on every push\n(tests, lint, Bandit, pip-audit)"]
        E["Actions: monthly data update\n(check → stage → validate → swap)"]
    end
    subgraph sc["Streamlit Community Cloud"]
        F["Public web app (9 main pages)\nHome · Estimate a price\nWhat can I afford? · Compare towns\nPrice trends · Lease left on a flat\nMillion-dollar flats\nHow accurate is it?\nHow the price is worked out\nAbout · Privacy · Terms"]
    end
    V(("Visitors\nno login"))
    A -- "metadata check + download" --> E
    E -- "commit only if updated" --> C
    B --> D
    C -- "redeploy on push" --> F
    B --> F
    F --> V
```

| Part | Service | Role |
|---|---|---|
| Source of truth | GitHub (public repository after release) | Code, docs, processed data, selected model, update log |
| Quality gate | GitHub Actions `ci.yml` | Ruff, full pytest suite, Bandit, pip-audit on every push and pull request |
| Data refresh | GitHub Actions `update-data.yml` | Monthly; never retrains the model; see [data_updates.md](data_updates.md) |
| Hosting | Streamlit Community Cloud | Runs `app/streamlit_app.py` from the repository |
| Data source | data.gov.sg APIs | Free; an optional API key raises rate limits |

**Why the data lives in the repository:** Community Cloud copies the repository into the app
and has no persistent storage of its own. Committing the processed files (16 MB) means the app
starts in seconds and never depends on data.gov.sg being up when a visitor arrives. Raw
downloads (82 MB) are never committed.

**Keeping the repository small:** the processed data is split into a static file
(`resale_history.parquet`, sales before 2017, 9.9 MB, committed once) and an updated file
(`resale_recent.parquet`, 3.7 MB). A monthly update adds about 4 MB of Git history, roughly
50 MB per year, well under GitHub's 1 GB recommendation. No-change and failed runs commit
nothing.

## 2. Data freshness shown to visitors

- **Home:** shows the latest complete month (currently November 2026).
- **About page:** gives the latest complete month, names any month still being recorded, and shows
  when the data was built or the sources were last checked.
- **Partial months:** December 2026 has 935 rows at build time (1,037 after the next update)
  against about 2,100 in a normal month. It is flagged and excluded from every trend, chart and
  model input.
- **Estimate a price:** "What the estimate uses" names the price-index quarter (currently July to
  September 2026, the latest
  published before the sale quarter).
- **Limitations:** model limitations and the "not a valuation" notice appear on Estimate a price,
  How accurate is it? and How the price is worked out. The footer of every page says estimates are
  not official valuations.

## 3. Free-service limits (checked 16 Dec 2026) and risks

| Service | Relevant limits (official docs) | Our measured usage | Risk and mitigation |
|---|---|---|---|
| Streamlit Community Cloud ([manage your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app), [status](https://docs.streamlit.io/deploy/streamlit-community-cloud/status)) | Memory about 690 MB minimum to 2.7 GB maximum ("may change at any time"); CPU 0.078–2 cores. Apps **sleep after 12 hours without traffic**; any visitor can wake them. Public repo means public app. Python 3.12 default. Hosted in the US. | See the memory table below. Cold start about 3.4 s plus container wake-up | Main risk: the memory allowance could be near the minimum. See the mitigations and fallback below. Sleeping means the first visitor after a quiet period waits about 30–60 s |
| GitHub ([large files](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)) | Files over 100 MiB blocked; warning at 50 MiB; repository ideally under 1 GB | Largest committed file 9.9 MB; about 31 MB in total | Low. The 222 MB Random Forest stays local (ignored by Git) |
| GitHub Actions ([billing](https://docs.github.com/en/billing/managing-billing-for-your-products/managing-billing-for-github-actions/about-billing-for-github-actions), [schedule](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows), [notifications](https://docs.github.com/en/actions/concepts/workflows-and-actions/notifications-for-workflow-runs)) | Standard runners free for **public** repositories (private: $12/month of included compute, then blocked). Schedules can be delayed at busy times. **Scheduled workflows in public repos are disabled after 60 days without repository activity.** Failure notifications for scheduled runs go to the user who created the workflow. | CI about 3–5 min per push; update about 3–5 min per month (up to about 20 min if the retry is used) | If the repository is quiet for 60 days, the monthly update stops. GitHub emails a warning; re-enable it with one click, or run it manually. The data then stays at its last good version |
| data.gov.sg ([rate limits](https://guide.data.gov.sg/developer-guide/api-overview/api-rate-limits.md), [API keys](https://guide.data.gov.sg/developer-guide/api-overview/how-to-request-an-api-key.md)) | Rate limits enforced since 31 Dec 2025. Without a key, 2 dataset downloads per 10 s; HTTP 429 above that | 7 metadata checks; up to 7 downloads per month, spaced 6 s apart, with retries | Low. Optional: a free key stored as the `DATA_GOV_SG_API_KEY` repository secret |

### Memory under realistic use (measured locally on Windows, 22 Dec 2026)

Pages are called by their current names. Until 29 Dec 2026, Price trends was called "Market
dashboard", Compare towns "Interactive Explorer", What can I afford? "Affordability" and Lease
left on a flat "Lease decay".

All 6 pages of that version, with a fresh server for each run. Scripted visitors stay connected and open each
page at the same instant, including estimates and different Compare towns filters.

| Scenario | Before: steady (peak) | Now: steady (peak) |
|---|---|---|
| **Full app, 1 visitor** | 0.81 GB (0.96 GB) | **0.51 GB (0.63 GB)** |
| **Full app, 5 simultaneous visitors** (2 runs) | 1.07 GB (1.39 GB) | **0.65 GB (0.93–1.03 GB)** |
| **Estimator-only fallback**, 5 visitors | 0.35 GB (0.40 GB) | not affected |

"Before" is the version with two copies of the full sales table in memory. The peak lasts only
while several visitors load Price trends at the same moment. Compare towns
adds almost nothing, because it shares the table used by Price trends. Different Price trends
filters per visitor were not part of this test.

**After adding What can I afford?, Lease left on a flat, Million-dollar flats and the Home summary**
(26 Dec 2026, one run of each, same method, measured before and after on the same day):

| Scenario | Before: steady (peak) | After: steady (peak) |
|---|---|---|
| **Full app, 1 visitor**, all pages opened | 0.54 GB (0.66 GB) | **0.54 GB (0.65 GB)** |
| **Full app, 5 simultaneous visitors**, all pages opened | 0.66 GB (1.00 GB) | **0.70 GB (1.03 GB)** |
| Only Home and the three new pages, 1 visitor | – | 0.18 GB (0.19 GB) |
| Only Home and the three new pages, 5 visitors | – | 0.21 GB (0.24 GB) |

**After the redesign** (29 Dec 2026, same method, measured before and after on the same day):

| Scenario | Before: steady (peak) | After: steady (peak) |
|---|---|---|
| **Full app, 1 visitor**, all pages opened | 522 MB (639 MB) | **421 MB (558 MB)** |
| **Full app, 5 simultaneous visitors**, all pages opened | 683 MB (972 MB) | **453 MB (553 MB)** |
| Harder test: 5 visitors open every tab, then each uses different Price trends filters (2 runs) | – | 470–496 MB (590–610 MB) |

What made the difference, with unchanged results:
- Home and Estimate a price read small summary files, never the full sales table.
- Work on the full table is done for one visitor at a time, and only the small answers are kept
  (`_small_answer` in `app/shared_data.py`).
- Tabs are worked out only when they are opened.

The pages added on 26 Dec read summary files of under 50 KB in total and never load the full sales table (a
test enforces this). The Million-dollar flats page shared one copy of the map with
Price trends, which now draws a simplified map of its own.

Earlier browser-based figures (16 Dec 2026, 5 pages, 5 visitors): 2.0 GB (2.17 GB) before the
first optimisation and 0.96 GB (1.03 GB) after it. The method was different, so they are not
directly comparable with the table above.

Fixes that made the difference, all with unchanged results:
- One shared read-only copy of the data for all visitors (`app/shared_data.py`).
- The partial month removed once, instead of on every chart, and only that one version of the
  sales table kept in memory.
- Only the 13 columns Price trends and Compare towns use are loaded, instead of
  all 24 (`DASHBOARD_COLUMNS` in `app/shared_data.py`).
- The trend calculation no longer copies the whole table (proven identical to the original
  method).
- Filtered views shared, with at most 3 cached filter combinations, expiring after 15 minutes.
- The estimator read only the 2017-onwards file (since 29 Dec, only small summary files).

**Remaining risk:** if Community Cloud gives the app the minimum allowance (about 690 MB),
the measured peaks fit, with about 80 MB to spare in the hardest test. More than 5 visitors at the
same moment were not tested, and memory use on Linux may differ. **Fallback:** deploy
`app/estimator_app.py` as the main file instead. It is the estimator alone, uses about 0.4 GB,
and runs without installing the project.

### Other risks
- **Redeploy after bot commits:** GitHub's documentation confirms that commits made by the
  workflow do not trigger other workflows. It does not say whether they trigger Streamlit's
  redeploy. Check this after the first real update: the date on the About page should change. If it
  doesn't, use "Reboot app" in Community Cloud once a month, or redeploy manually.
- **Model ageing:** the model is not retrained automatically (by design); see
  [model_management.md](model_management.md).
- **Third-party map tiles:** the map on Million-dollar flats loads CARTO/OpenStreetMap tiles in the visitor's
  browser. Everything else works without them.
- **Time zone:** Community Cloud runs in the US, so "today" (the latest selectable sale month)
  can differ from Singapore time by a day at month boundaries. This is harmless.

## 4. GitHub Actions permissions: exactly what is needed and why

| Workflow / job | `GITHUB_TOKEN` permission | Why |
|---|---|---|
| `ci.yml` (test, security) | `contents: read` | Check out the code. Nothing is written |
| `update-data.yml` | `contents: write` | Push the commit containing refreshed data; only happens when the status is `updated` |
| Run-log artifact upload | none extra | Uses the Actions runtime, not repository contents |

Repository settings required:
1. **Settings → Actions → General → Workflow permissions:** the workflow file already declares
   `contents: write`. On a personal repository this is sufficient even with the read-only
   default ([docs](https://docs.github.com/en/actions/tutorials/authenticate-with-github_token)).
   If GitHub still refuses the push, choose "Read and write permissions".
2. **Secrets (optional):** `DATA_GOV_SG_API_KEY`. No other secret is used anywhere.
3. **Notifications:** the repository owner's GitHub notification settings for Actions should
   include failed runs (email or web). Scheduled-run notifications go to the user who created
   the workflow, which is the repository owner.
4. **Branch protection (optional):** if `main` is protected, allow the GitHub Actions bot to
   push, or the update commit will be rejected (the run then fails and sends a notification;
   data stays at its last good version).

Schedule: `cron: "17 3 2 * *"` is 03:17 UTC (11:17 Singapore time) on the 2nd of every month.
Scheduled workflows only run on the default branch.

## 5. Readiness checks

| Check | Result |
|---|---|
| Dependency compatibility | All runtime packages pinned in `requirements.txt`; Python 3.12 (Community Cloud default); `pip check` clean |
| Package import without installation | `app/streamlit_app.py` and `app/shared_data.py` add `src/` to the import path, so Community Cloud (which only installs `requirements.txt`) can import `hdb`. This works for the full app and the estimator-only fallback |
| Relative paths | All paths are built from the project folder (`hdb.config.PROJECT_ROOT`); tested from a different folder |
| Secrets | None needed to run the app. The optional data.gov.sg key is read only from the environment and sent only to `*.data.gov.sg` (tested) |
| Startup | About 3.4 s locally (imports 1.3 s, data 1.1 s, model and explainer 0.6 s) |
| Persistent storage | **Not needed.** The app only reads repository files; data updates arrive as commits |
| Fresh-clone test (22 Dec 2026) | Only the files Git would publish (175 files, 25 MB) were copied to a new folder. **174 tests passed and 2 were skipped** (both check the local-only Milestone 4 comparison model; no production feature is skipped). The tests open all 6 pages of the full app and the estimator-only fallback, without installing the project. An earlier check with a real server from such a copy (16 Dec 2026, before the Interactive Explorer page) served the then 5 pages without errors |
| Public-app settings (`.streamlit/config.toml`) | `toolbarMode = "viewer"` (no developer menu), `showErrorDetails = "none"` (no tracebacks), XSRF protection on, uploads limited (the app has none), usage statistics off (some were still sent on the live app: see the Privacy page) |
| Visitor privacy | No login, no data stored from visitors, no uploads, and the app adds no analytics. Streamlit's hosting does use cookies and analytics; the app's Privacy page lists them. Estimator inputs stay in the visitor's session only |

## 6. Steps to publish and deploy

Each step is carried out only after review. All steps are complete except D (optional) and E.

**A. First local commit.** Done.

**B. Create the GitHub repository.** Done: `singapore-hdb-intelligence`, **private**, created
without a README, `.gitignore` or licence (these already exist in the project). GitHub Actions
were disabled under **Settings → Actions → General** before the first push, so no workflow ran.

**C. Push.** Done:
```powershell
git remote add origin https://github.com/kushalsrisai1-del/singapore-hdb-intelligence.git
```
```powershell
git push -u origin main
```
Actions were enabled later (**Settings → Actions → General → Allow all actions and reusable
workflows**), and CI passes on Linux (tests, lint, Bandit, pip-audit).

**D. Optional API key:** request it on data.gov.sg, then add it under **Settings → Secrets and
variables → Actions → New repository secret** as `DATA_GOV_SG_API_KEY`. Never put it in code
or commit it.

**E. Update workflow:** check the permissions in section 4, then run it once by hand
(**Actions → Update HDB data → Run workflow**). Confirm the outcome on the run page and, if it
reports `updated`, check the new commit.

**F. Make the repository public.** Done. (Not required for a public app, because Community Cloud
can also deploy one app from a private repository, but it gives free Actions minutes.)
**Settings → General → Danger zone → Change visibility → Public**.

**G. Deploy on Streamlit Community Cloud.** Done (repository owner, signed in with GitHub):
share.streamlit.io → **Create app** → choose the repository, branch `main`, main file
`app/streamlit_app.py` (or `app/estimator_app.py` for the lighter fallback). Under Advanced
settings choose Python **3.12** (the form suggested 3.14); no secrets are needed. Deploy, then test all pages and one
estimate.

**H. After launch:** the app URL is in the README. Every push to `main` updates the live app.
After the first monthly update, confirm the
app shows the new data month (see the redeploy risk above).
