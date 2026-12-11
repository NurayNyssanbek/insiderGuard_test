# Architecture

```
 CERT logs (logon, device, file, email, http) + answers/ + LDAP
        │
 [1] Ingestion & validation ── chunked CSV reading, checksums, schema / key / range checks   data/
        │
 [2] Feature store ── Parquet, one row per (user, day), 21 features + label + scenario       data/build.py
        │
 [3] Chronological split ── train 60% · validation 20% · test 20% (by day)                  split.py
        │
 [4] Profiling ── global norm (train only) · personal norm (previous 30 active days)        profiling.py
        │
 [5] Detection ── rules · global/personal statistical · global IF · LOF · IF + profile      detectors/
        │
 [6] Hybrid ranking ── per-day ranks, w chosen on validation, daily top-K                  ranking.py
        │
 [7] Explanation ── top-3 personal deviations per alert                                    explain.py
        │
 [8] Export ── scores, alert queue, users, norms, results  (Pre-defense 2: PostgreSQL)      pipeline.py
        │
 [9] REST API (FastAPI) ──► [10] Analyst console (6 screens, verdicts)                      web/

 [E] Evaluation (offline) ── Recall@K, Precision@K, AP, seeds, bootstrap CI, match rate     evaluation/
```

## Status for Pre-defense 1

| Component | Status |
|---|---|
| 1–3 Ingestion, features, validation, split | done, tested |
| 4 Personal and global profiles, cold start | done, no-future-data tests |
| 5 Six detectors behind one interface | done |
| 6 Hybrid with validation-only weight, top-K | done |
| 7 Explanations + scenario match rate | done |
| 8 File export (Parquet / JSON) | done — PostgreSQL in Pre-defense 2 |
| 9 FastAPI read API + verdicts | done — roles, audit log in Pre-defense 2 |
| 10 Console: dashboard, alerts, details, users, profile, analytics | done |
| E Evaluation with 5 seeds and bootstrap CIs | done |
| Docker Compose, r6.2, autoencoder | Pre-defense 2 |

## Design rules

* **No future data.** Personal norms use earlier days only; global norms, imputation and models use the
  training period only; labels are used only to pick the hybrid weight on validation and to evaluate.
* **Detection logic is independent of storage and UI.** The console reads through `web/repository.py`; swapping
  files for PostgreSQL changes that class only.
* **Reproducible.** Parameters in `configs/`, fixed seeds, cached features, `results.json` per run.
