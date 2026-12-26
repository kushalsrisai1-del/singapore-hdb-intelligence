# Automated Data Updates

`python -m hdb.update` keeps the published data current. It runs monthly in GitHub Actions
(`.github/workflows/update-data.yml`) and can also be started by hand ("Run workflow", or
locally). **It never retrains or replaces the model.**

## Workflow

```mermaid
flowchart TD
    S["Monthly schedule (2nd, 03:17 UTC)\nor manual run"] --> M["Check source metadata\n(7 cheap API calls)"]
    M -->|"no dataset changed"| N["no_change: nothing committed"]
    M -->|"a dataset changed"| D["Download ALL datasets\ninto a staging folder"]
    D --> P["Rebuild processed data in staging\n(normal cleaning + validation)"]
    P --> C{"Safety checks\nvs current data"}
    C -->|fail| F["failed: live data untouched\nnothing committed\n1 automatic retry after 15 min"]
    C -->|pass, data identical| N
    C -->|pass, data changed| U["Swap files all-or-nothing\n(roll back on any error)"]
    U --> L["updated: commit data +\nupdate-log entry together\n→ app redeploys"]
    F --> R["Run marked FAILED\n→ GitHub failure notification\nrun log kept as artifact (90 days)"]
```

## Three possible outcomes

| Status | What changes in the repository | Exit code | Commit |
|---|---|---|---|
| `updated` | Processed data files that changed, `reports/data_quality.json`, `reports/data_manifest.json`, plus one entry in `reports/data_updates.json` | 0 | One commit: "Data update YYYY-MM-DD" |
| `no_change` | Nothing (also when a source re-publishes identical data) | 0 | None |
| `failed` | **Nothing.** The previous valid dataset stays exactly as it was | 1 | None |

**Failure records are kept apart from data commits.** Every run (`updated`, `no_change` or
`failed`) is written to `logs/data_update_runs.json`. That folder is never committed; it is
uploaded as a downloadable workflow artifact for 90 days. The committed
`reports/data_updates.json` contains **successful data updates only**, so a failed run can
never appear as an update.

## Safeguards

| Requirement | How it is met |
|---|---|
| Check official sources regularly | Monthly schedule (03:17 UTC on the 2nd, avoiding the busy top of the hour) plus manual runs. Compares each dataset's `lastUpdatedAt` with the committed `reports/data_manifest.json` |
| Detect new or updated datasets | Any change in a source date triggers a staged rebuild. If the rebuilt data is identical, nothing is touched |
| Validate new data | Full pipeline validation: required columns, no missing key values, positive prices and areas, known flat types, no future months. The small summary files are rebuilt in the same step, and their totals must match the sales data |
| Avoid duplicate records | Each dataset is **replaced in full** from the official source, never appended, so the same sale cannot be added twice. Also rejected if the share of exact duplicates rises by more than 0.1 percentage points |
| Make source revisions visible | Each update records exact `rows_added` and `rows_removed`, by month (rows compared on all their fields, with duplicates counted) |
| Safety limits | Rejected if: columns changed; total rows fall by more than 0.5%; more than 0.1% of existing rows would be removed; the latest month goes backwards; pre-2017 history changes by more than 0.5%; duplicates rise |
| Preserve existing data on failure | Everything is built in `data/interim/update_staging/`. Publishing copies new files next to the live ones first, then swaps them in, moving each live file aside as `.bak`. **If any step fails, every `.bak` is restored.** Tested by forcing a failure halfway through the swap |
| Retries | Each API call retries up to 5 times with increasing waits (rate limits, server errors, network errors). The whole update is retried once after 15 minutes |
| Report failures clearly | The run ends red and GitHub emails a failure notification (to the person who created the workflow). A short summary appears on the run page, and the full run log is an artifact. Download links are logged without their temporary signatures |
| Record timestamps and sources | Update entries record start and finish times, changed datasets, rows before and after, rows added and removed by month, latest month and files changed. The manifest records dataset IDs, source dates, download times and checksums |
| No model changes | Only processed data and data reports change. The estimator automatically uses newer price-index quarters once they are published |

## Live verification (16 Dec 2026, on a scratch copy; project data untouched)

data.gov.sg had republished the 2017-onwards dataset since our build. The update detected it,
downloaded and validated everything, passed all safety checks and replaced only the recent-data
file and two reports. Checked row by row against the current data:
- **Pre-2017 history file:** byte-for-byte identical.
- **Net +101 rows (993,104 → 993,205)** = **102 new December 2026 sales** − **1 November 2026
  sale** (Choa Chu Kang, 3-room) that HDB removed from its republished file. Our update
  mirrors the official file, so it correctly drops the withdrawn record. This is now recorded
  explicitly: `rows_added = 102 (2026-12)`, `rows_removed = 1 (2026-11)`, well inside the
  safety limit of 993 removals.
- **Every other row** from January 1990 to November 2026 is unchanged.
- **December 2026** (now 1,037 rows) is still flagged as a partial month, and excluded from trends
  and from modelling.

## Tests (`tests/test_update.py`, 17 tests, no network)
They cover these outcomes and safeguards:
- no change;
- source re-published identical data;
- genuinely new sales (only the recent file and its summaries change);
- a failed download;
- invalid new data;
- a summary file that does not match the sales;
- a metadata failure;
- **a crash halfway through swapping files (full rollback)**;
- mass removal rejected;
- added and removed rows recorded;
- the status file read by the workflow after a retry;
- every safety check;
- log trimming.

For every failure type, the tests confirm that no committed file changes and no entry
reaches the committed log. The workflow's retry logic was also simulated for three cases:
success, failure then success, and two failures.

## Running it locally

```powershell
python -m hdb.update            # check and update if needed
python -m hdb.update --force    # rebuild even if no source changed
```
Note: a local update changes the processed data that the committed Milestone 3–5 reports were
built from. Those reports describe the 15 Dec 2026 data snapshot.
