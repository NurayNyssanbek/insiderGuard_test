# InsiderGuard

User behavior analytics (UBA) prototype for insider-threat detection on the CERT Insider Threat dataset.

InsiderGuard scores every user-day against the employee's **own** behavioral baseline, combines personal and
global anomaly detectors into a hybrid score, and gives the analyst a **daily ranked queue of top-K alerts**,
each explained by its three strongest deviations. Evaluation is strictly chronological and budget-aware
(Recall@K / Precision@K per day).

> Work in progress. Full instructions are added as the components land.
