# PO Prediction tab — setup notes

## What was added

| File | Change |
|---|---|
| `po_prediction.py` | **new** — feature builder (same rules as training), scorer and the Streamlit tab UI |
| `models/po_model.joblib` | **new** — ExtraTrees classifier (500 trees, depth 6), 18 features, 1.2 MB compressed |
| `app.py` | 4 small edits: tab registered last in Deep-Dive (`tab_names.append("PO Prediction")`), render block before `Breakdown`, banner bumped to v28.9, sidebar caption updated |

## Where does the .joblib file go?

**In the repo, committed to git — not in Streamlit secrets.**

```
vizva-dashboard/
├── app.py
├── po_prediction.py
├── models/
│   └── po_model.joblib      ← here (1.2 MB, fits GitHub's 100 MB limit)
└── requirements.txt
```

`po_prediction.py` resolves the path relative to itself (`Path(__file__).parent / "models" / "po_model.joblib"`),
so no configuration is needed on Streamlit Community Cloud / any host that runs the repo.
It is loaded once per process through `@st.cache_resource` (`joblib.load`), so the ~1.2 MB file is read
a single time, not on every rerun.

Why not other places:
- `st.secrets` is for text/JSON only — it cannot hold a binary model file.
- `requirements.txt` can't install models; `joblib` ships with `scikit-learn`, which is already a dependency.
- Hosting externally (S3/GCS) would need credentials and a network hop on cold start — unnecessary at this size.

## Commit & deploy

```bash
git add app.py po_prediction.py models/po_model.joblib README_PO_PREDICTION.md
git commit -m "Add PO Prediction tab (ExtraTrees model, last-30-day candidates)"
git push
```

(Alternative: apply `po_prediction.patch` to `app.py` instead of copying the full file.)

## What the tab does

1. Reads the already-fetched, already-cached API frame (`all_case_df`) — no new API call.
2. Selects candidates with at least one row in the last **N days** (selector: 7 / 14 / 30 / 60 / 90, default 30).
3. Rebuilds the 18 training features **for those candidates only**, over their full history:
   - `Interviews` = completed, non-Self rows with support in {Interview Support, Mock Interview}
   - round buckets `1st..5th`, `Screening`, `Tech/Coding`, `Final` (priority rules identical to training)
   - `Tech_Assmt` / `Behav_Assmt` from Assessment Support rows (completed, non-Self), classified from `feedback`
   - `Tech_conv` / `Behav_conv` = assessment matched by an interview for the same candidate + company,
     any status/any expert, dated 0–45 days after the assessment
   - `Technology_Code` = per-candidate mode of `tech_canon`, mapped to the 17-bucket ordinal used in training
   - `Location` = 0 (UK) by default; selector allows 1 (US) — the model was trained on UK + US rows
4. Scores every candidate with `predict_proba` and shows: KPI row (candidates scored, expected POs = Σp,
   high-confidence ≥ 60 %, medium 40–60 %), ranked table with progress bars, CSV download,
   and four sub-views — probability distribution, average probability by technology, model feature
   importance, and the high-confidence profile.

## Validation performed

- Feature builder re-run on the original UK export and compared with the training table (`master_features`):
  **197 / 197 candidates match on all 16 count features and on the technology label** (verified after the run).
- Note: the builder deliberately reproduces the training pipeline's conversion lookup key (interview target names are
  matched on strip+lower without inner-whitespace collapse). Three candidates with double spaces in their name
  therefore score exactly as in training (0 conversions) instead of gaining one.
- Model CP: 5-fold × 3 repeats — ROC-AUC **0.771 ± 0.029**, PR-AUC 0.625, accuracy 0.713, F1 0.625, Brier 0.191.

## Caveats

- Probabilities are best used for **ranking/filtering**; treat a point value as ±0.1.
- The window selects *who* is scored; features use each candidate's full history (same as training).
- The model expects the UK canonical technology labels (`tech_canon`); the dashboard already produces them
  via `add_canonical_columns()`.
