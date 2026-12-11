"""Daily replay: score every user-day and write what the analyst console reads.

All statistics are computed from past days (profiles) or from the training period (global norms, models), so
scoring the whole timeline at once gives exactly the scores a day-by-day batch would have produced.

Files in outputs/<dataset>/:
  scores.parquet   one row per user-day: split, day index, every detector score, hybrid score and daily rank
  alerts.parquet   daily top-K queue (K = k_export) for the validation and test periods, with explanations
  users.parquet    per-user summary for the Users screen (role, activity, alerts, max score)
  norms.json       training-period global norms and hour medians (to rebuild a user's profile on demand)
  meta.json        run metadata: dataset, split dates, hybrid weight, budgets
  results.json     evaluation results (written by the experiment)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Settings
from .data.ldap import load_ldap
from .data.schema import FEATURES, HOUR_FEATURES
from .evaluation.experiment import HYBRID_KEY, ExperimentResult, run_experiment, save_results
from .explain import explain_rows, to_text
from .ranking import daily_rank

K_EXPORT = 20


def _day_index(day: pd.Series) -> pd.Series:
    first = day.min()
    return ((day - first).dt.days + 1).astype("int32")


def export(result: ExperimentResult, settings: Settings, day_range: tuple[int, int] | None = None,
           k_export: int = K_EXPORT, log=print) -> Path:
    out = settings.out_dir
    out.mkdir(parents=True, exist_ok=True)
    data = result.data
    k_main = settings.evaluation.k_main

    scores = data[["user", "day", "split", "label", "scenario", "cold_start"]].copy()
    scores["day_index"] = _day_index(data["day"])
    for key, s in result.scores.items():
        scores[key] = s.astype("float32")
    scores["rank"] = daily_rank(result.scores[HYBRID_KEY], data["day"]).astype("int32")
    scores.to_parquet(out / "scores.parquet", index=False)

    window = (data["split"] != "train").to_numpy()
    if day_range:
        lo, hi = day_range
        window &= scores["day_index"].between(lo, hi).to_numpy()
    queue = np.flatnonzero(window & (scores["rank"] <= k_export).to_numpy())
    reasons = explain_rows(queue, result.profiles, settings.explain.top_n)
    alerts = scores.iloc[queue].copy()
    alerts["score"] = alerts[HYBRID_KEY]
    alerts["alert_id"] = [f"A-{d}-{r:04d}" for d, r in zip(alerts["day_index"], alerts["rank"], strict=True)]
    alerts["reasons"] = [json.dumps(reasons[i]) for i in queue]
    alerts["explanation"] = [to_text(reasons[i]) for i in queue]
    alerts = alerts.sort_values(["day", "rank"]).reset_index(drop=True)
    alerts.to_parquet(out / "alerts.parquet", index=False)

    in_queue = window & (scores["rank"] <= k_main).to_numpy()
    active = scores.groupby("user").agg(active_days=("day", "size"), first_day=("day", "min"),
                                        last_day=("day", "max"))
    q = scores[in_queue].groupby("user").agg(alerts=("day", "size"), last_alert=("day", "max"))
    peak = scores[window].groupby("user")[HYBRID_KEY].max().rename("max_score")
    last_cold = scores.groupby("user")["cold_start"].last().rename("cold_start_now")
    users = active.join([q, peak, last_cold]).reset_index()
    users["alerts"] = users["alerts"].fillna(0).astype(int)
    ldap = load_ldap(settings.raw_path)
    users = users.merge(ldap, on="user", how="left")
    users["insider"] = users["user"].isin(data.loc[data["label"] == 1, "user"])
    users.to_parquet(out / "users.parquet", index=False)

    train = data["split"] == "train"
    norms = {
        "features": FEATURES,
        "global_mean": result.profiles.global_mean.round(6).to_dict(),
        "global_std": result.profiles.global_std.round(6).to_dict(),
        "hour_medians": data.loc[train, HOUR_FEATURES].median().round(4).to_dict(),
        "profile": {"window": settings.profile.window, "min_days": settings.profile.min_days,
                    "sd_smoothing": settings.profile.sd_smoothing},
    }
    (out / "norms.json").write_text(json.dumps(norms, indent=2), encoding="utf-8")

    first_day = data["day"].min()
    meta = {**result.meta, "first_day": str(first_day.date()), "k_main": k_main, "k_export": k_export,
            "hybrid_weight": result.weight, "hybrid_components": list(settings.hybrid.components),
            "detectors": result.names, "features_path": str(settings.features_path),
            "day_range": list(day_range) if day_range else None,
            "test_day_range": [int(scores.loc[data["split"] == "test", "day_index"].min()),
                               int(scores.loc[data["split"] == "test", "day_index"].max())]}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log(f"exported {len(scores):,} scored user-days, {len(alerts):,} queued alerts, {len(users):,} users -> {out}")
    return out


def run(settings: Settings, day_range: tuple[int, int] | None = None, log=print) -> ExperimentResult:
    """Experiment + export in one go (what `insiderguard run` does)."""
    result = run_experiment(settings, log=log)
    save_results(result, settings)
    export(result, settings, day_range, log=log)
    return result
