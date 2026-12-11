# InsiderGuard

User behavior analytics (UBA) prototype for insider-threat detection on the CERT Insider Threat dataset.

InsiderGuard scores every user-day against the employee's **own** behavioral baseline, combines personal and
global anomaly detectors into a **hybrid score**, and gives the analyst a **daily ranked queue of top-K alerts**,
each explained by its three strongest deviations. Evaluation is strictly chronological and budget-aware:
how many malicious user-days an analyst who reviews K alerts per day would actually see (Recall@K).

Architecture and status: [docs/architecture.md](docs/architecture.md).

## Quick start (synthetic data, ~1 minute)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make demo                  # demo-data -> build -> run -> serve
# open http://127.0.0.1:8000  (API docs: /docs)
```

## Real data: CERT r5.2

The CERT data is licensed and is **never committed**. Download `r5.2.tar.bz2` and `answers.tar.bz2` from
[KiltHub](https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247).

* **Google Colab (recommended, the logs are large):** open `notebooks/colab_run.ipynb` and run it top to bottom.
  Download the results zip and unpack it into the repository (`outputs/r5.2/`, `data/features/`).
* **Locally:** extract into `data/raw/r5.2/` (with `answers/` inside), then:

```bash
insiderguard build         # raw logs -> labelled user-day features (data/features/userday_r5.2.parquet)
insiderguard run           # all detectors, 5 seeds, CIs, explanations -> outputs/r5.2/
insiderguard serve         # analyst console
```

`insiderguard evaluate` runs only the experiment; `insiderguard run --range 418:521` limits the exported alert
queue to a range of day indices. Use `--dataset r6.2` (or `demo`) and `--config file.yaml` to switch setups.

## Method in one screen

| Step | What | Where |
|---|---|---|
| Features | 21 behavioral counts per user-day from logon, device, file, email and web logs | `data/raw_logs.py` |
| Labels | malicious user-day = any event of an insider listed in `answers/` | `data/labels.py` |
| Split | chronological by day: 60% train / 20% validation / 20% test | `split.py` |
| Personal profile | z-score vs the user's previous 30 active days (min 7, current day excluded); cold start → global norm | `profiling.py` |
| Detectors | rule baseline, global & personal statistical, global Isolation Forest, LOF, IF + profile | `detectors/` |
| Hybrid | w · rank(personal statistical) + (1 − w) · rank(IF + profile), ranks within each day, w ∈ {0.25, 0.5, 0.75} chosen on validation | `ranking.py` |
| Evaluation | Recall@K, Precision@K (K = 5…100), AP, ROC-AUC, false alerts/day, detection delay, 5 seeds, bootstrap CI over days | `evaluation/` |
| Explanations | top-3 features by personal deviation; match rate vs the true scenario | `explain.py` |
| Console | FastAPI JSON API + 6 screens: dashboard, alerts, alert details, users, user profile, model analytics | `web/` |

Leakage guards (all tested): labels are never used for fitting; models, global norms and imputation use the
training period only; a personal profile only sees earlier days.

## Repository layout

```
configs/            default.yaml (all parameters), colab.yaml
src/insiderguard/
  data/             raw-log features, labels, LDAP context, validation, synthetic generator
  detectors/        rule, statistical, Isolation Forest, LOF
  evaluation/       metrics, bootstrap, experiment runner
  profiling.py      global and personal norms
  ranking.py        daily ranks, hybrid score, top-K
  explain.py        alert explanations
  pipeline.py       daily replay export for the console
  web/              FastAPI app, repository (files now, PostgreSQL next), templates
tests/              unit, leakage, pipeline and API tests on synthetic data
notebooks/          Colab runner for the full CERT r5.2 experiment
```

## API

| Method | Path | |
|---|---|---|
| GET | `/api/alerts?day=&k=&status=` | daily queue |
| GET | `/api/alerts/{id}` | alert with reasons and score breakdown |
| POST | `/api/alerts/{id}/verdict` | `{"verdict": "confirmed" \| "benign" \| "follow_up", "comment": ""}` |
| GET | `/api/users`, `/api/users/{id}` | users, personal profile |
| GET | `/api/metrics`, `/api/meta` | experiment results, run metadata |

## Roadmap

* Pre-defense 2: PostgreSQL alert store, Docker Compose, roles and audit log, CERT r6.2, autoencoder baseline.
* Pre-defense 3: false-positive analysis, peer-group baseline, SHAP for the IF part, performance tests.

## Limitations

CERT is synthetic: behavior is more regular than in a real organisation. An anomaly is not proof of intent —
the system prioritises cases for review; the decision stays with the analyst.
