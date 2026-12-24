# Fast start: persistent sentiment memo + snapshot reader

## Why it was slow again

Measured on the 2026 export (3,999 rows, 2,987 scored), single process, warm:

| Stage | Time |
|---|---:|
| `normalize` + `filter_current_year` | 0.01 s |
| `add_canonical_columns` (company + tech) | 0.08 s |
| **`add_sentiment_column` (VADER, 3,462 distinct texts)** | **12.44 s** |
| `to_excel_bytes` (Download Raw Data) | 1.73 s |
| `add_start_time_columns` | 0.02 s |
| **Total transform** | **14.27 s** |

On top of this sits the API fetch (N pages of 500 rows — 4 at a time since the
ThreadPool change) and the 30-minute `@st.cache_data` TTL.

Streamlit Community Cloud puts an app to sleep after 12 hours without traffic;
waking it starts a fresh container. That wipes the in-memory cache and the
in-process VADER memo, so the first visitor after a sleep (or after any
redeploy) pays the full 14 s again. "Fast yesterday" = the container was warm.
Threads do not help here: VADER is CPU-bound Python under the GIL.

## What changed in app.py

1. **`data/sentiment_memo.json`** — the VADER memo is now keyed by a hash of the
   feedback text and loaded from this file at import (`_load_sent_memo()`), then
   written back after the pipeline (`_save_sent_memo()`). 3,462 texts are already
   in the file; unknown texts are still scored and appended.
   Result: `add_sentiment_column` drops from **12.4 s to ~0.2 s** on a cold start.
2. **`SNAPSHOT_URL` secret (optional)** — if set, `fetch_snapshot_data()` reads a
   single parquet / csv.gz built by `snapshot_build.py` instead of paging the
   API; on any error it falls back to `fetch_all_data()`.
3. `add_sentiment_column()` skips rows that already carry a sentiment (both the
   memo path and the snapshot path are safe).
4. `requirements.txt` gains `pyarrow` (parquet).

## Snapshot ("OLAP") — build every 5 minutes, read in ~1 s

```
scheduler (every 5 min)                  storage (private)             dashboard
GitHub Action / cron / Cloud Scheduler -> snapshot_build.py  --PUT-->  bucket / URL  --> SNAPSHOT_URL secret
                                        app-case.parquet              -> fetch_snapshot_data()
                                        app-case.csv.gz                  (~1 s, 1 request)
```

`snapshot_build.py` fetches `/api/app-case` with the same paging rules (6 pages
in parallel), writes `app-case.parquet` + `app-case.csv.gz` + `meta.json`, and
optionally uploads with HTTP PUT to `UPLOAD_URL` (presigned S3 / R2 / Supabase).

`.github/workflows/appcase_snapshot.yml` runs it every 5 minutes. Set the repo
secrets: `VIZVA_API_KEY`, `VIZVA_BASE_URL`, `SNAPSHOT_UPLOAD_URL`,
`SNAPSHOT_UPLOAD_TOKEN`. In Streamlit secrets add `SNAPSHOT_URL` pointing to the
uploaded `app-case.parquet`.

### Notes

* **Do not commit the snapshot to this repo — it is public.** The snapshot contains
  candidate names and feedback. Use a private bucket or a private repo.
* GitHub scheduled workflows are best-effort: the minimum interval is 5 minutes
  but runs can be delayed; a 5-minute cadence also consumes Actions minutes on a
  private repo. 15–30 minutes is a cheaper compromise. Any scheduler works —
  `snapshot_build.py` is plain Python.
* When `SNAPSHOT_URL` is not set the app still works as before (API path).
* If you want DuckDB later: `duckdb.sql("SELECT * FROM read_parquet('...')")`
  works directly on the same file; nothing in the snapshot format blocks it.
