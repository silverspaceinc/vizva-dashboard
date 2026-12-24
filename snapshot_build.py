#!/usr/bin/env python3
"""Build a snapshot of the Vizva app-case table for the dashboard.

The dashboard's cold start pages /api/app-case (N round-trips) and then runs
normalize -> canonicalise -> sentiment. This script does the fetch once, on a
schedule, and writes one file the dashboard can load in about a second.

Outputs (default folder: snapshot/):
    app-case.parquet     raw /api/app-case rows (same columns as the API)
    app-case.csv.gz      same rows, gzipped CSV (fallback if pyarrow is missing)
    meta.json            generated_at, rows, columns

Env:
    API_KEY, BASE_URL      same values as the Streamlit secrets
    SNAPSHOT_OUT           output folder (default: snapshot)
    UPLOAD_URL             optional: HTTP PUT target (S3/R2/Supabase presigned URL)
    UPLOAD_TOKEN           optional: bearer token for UPLOAD_URL
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd
import requests

API_KEY = os.environ.get("API_KEY", "")
BASE_URL = os.environ.get("BASE_URL", "").rstrip("/")
PAGE_LIMIT = int(os.environ.get("API_PAGE_LIMIT", "500"))
WORKERS = int(os.environ.get("API_PAGE_WORKERS", "6"))
OUT = os.environ.get("SNAPSHOT_OUT", "snapshot")
ATTEMPTS = 4


def _get(session, offset):
    last = None
    for i in range(ATTEMPTS):
        try:
            r = session.get(BASE_URL + "/api/app-case", headers={"x-api-key": API_KEY},
                            params={"limit": PAGE_LIMIT, "offset": offset}, timeout=(10, 90))
            r.raise_for_status()
            return r.json()["data"]
        except Exception as exc:                       # noqa: BLE001
            last = exc
            time.sleep(1.5 ** i)
    raise RuntimeError("page " + str(offset) + " failed: " + repr(last))


def fetch_all():
    session = requests.Session()
    rows, offset = [], 0
    while True:
        offsets = [offset + i * PAGE_LIMIT for i in range(WORKERS)]
        got = {}
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futs = {pool.submit(_get, session, o): o for o in offsets}
            for fut in as_completed(futs):
                got[futs[fut]] = fut.result()
        stop = False
        for o in offsets:
            batch = got.get(o) or []
            if not batch:
                stop = True
                break
            rows.extend(batch)
            if len(batch) < PAGE_LIMIT:
                stop = True
                break
        if stop:
            break
        offset += PAGE_LIMIT * WORKERS
    return pd.DataFrame(rows)


def main():
    if not API_KEY or not BASE_URL:
        print("API_KEY / BASE_URL not set", file=sys.stderr)
        return 2
    os.makedirs(OUT, exist_ok=True)
    df = fetch_all()
    if df.empty:
        print("empty response - leaving the previous snapshot untouched", file=sys.stderr)
        return 1
    df.to_parquet(os.path.join(OUT, "app-case.parquet"), index=False)
    df.to_csv(os.path.join(OUT, "app-case.csv.gz"), index=False, compression="gzip")
    meta = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows": int(len(df)), "columns": [str(c) for c in df.columns]}
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print("snapshot:", meta["rows"], "rows ->", OUT)

    upload = os.environ.get("UPLOAD_URL", "").strip()
    if upload:
        token = os.environ.get("UPLOAD_TOKEN", "").strip()
        headers = {"Authorization": "Bearer " + token} if token else {}
        with open(os.path.join(OUT, "app-case.parquet"), "rb") as fh:
            r = requests.put(upload, data=fh.read(), headers=headers, timeout=(10, 120))
        r.raise_for_status()
        print("uploaded ->", r.status_code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
