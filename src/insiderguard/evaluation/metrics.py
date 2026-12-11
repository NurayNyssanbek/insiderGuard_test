"""Budget-aware evaluation: what an analyst who reviews K alerts per day would catch."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ..ranking import top_k


def budget_metrics(score: np.ndarray, data: pd.DataFrame, mask: np.ndarray, k: int) -> dict[str, float]:
    """Recall@K, Precision@K and workload figures over the days in `mask`."""
    sel = top_k(score, data["day"], mask, k)
    y = data["label"].to_numpy()
    hits = int(y[sel].sum())
    positives = int(y[mask].sum())
    n_alerts = int(sel.sum())
    n_days = int(data.loc[mask, "day"].nunique())
    caught = data.loc[sel & (y == 1), "user"]
    return {
        "recall": hits / positives if positives else float("nan"),
        "precision": hits / n_alerts if n_alerts else float("nan"),
        "hits": hits,
        "positives": positives,
        "alerts": n_alerts,
        "insiders_caught": int(caught.nunique()),
        "insiders_total": int(data.loc[mask & (y == 1), "user"].nunique()),
        "false_alerts_per_day": (n_alerts - hits) / n_days if n_days else float("nan"),
    }


def detection_delay(score: np.ndarray, data: pd.DataFrame, mask: np.ndarray, k: int) -> float:
    """Mean days from an insider's first malicious day (inside mask) to the first day they are in the queue
    on a malicious day. Insiders never caught are ignored; NaN if none caught."""
    sel = top_k(score, data["day"], mask, k)
    y = data["label"].to_numpy() == 1
    mal = data.loc[mask & y, ["user", "day"]]
    hit = data.loc[sel & y, ["user", "day"]]
    if hit.empty:
        return float("nan")
    first_mal = mal.groupby("user")["day"].min()
    first_hit = hit.groupby("user")["day"].min()
    delay = (first_hit - first_mal.reindex(first_hit.index)).dt.days
    return float(delay.mean())


def ranking_metrics(score: np.ndarray, data: pd.DataFrame, mask: np.ndarray) -> dict[str, float]:
    """Threshold-free metrics. ROC-AUC is reported only for comparability with prior work."""
    y = data.loc[mask, "label"].to_numpy()
    s = score[mask]
    if y.min() == y.max():
        return {"AP": float("nan"), "ROC_AUC": float("nan")}
    return {"AP": float(average_precision_score(y, s)), "ROC_AUC": float(roc_auc_score(y, s))}
