"""End-to-end experiment: data -> profiles -> detectors -> hybrid -> budget metrics, seeds, CIs, explanations."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ..config import Settings
from ..data.build import build_dataset
from ..data.validate import validate_features
from ..detectors import build_detectors
from ..explain import explain_rows, match_rate
from ..profiling import Profiles, build_profiles
from ..ranking import choose_weight, hybrid, top_k
from ..split import SplitInfo, chronological_split, summarize
from .bootstrap import recall_ci
from .metrics import budget_metrics, detection_delay, ranking_metrics

HYBRID_KEY, HYBRID_NAME = "hybrid", "Hybrid (ours)"


@dataclass
class ExperimentResult:
    data: pd.DataFrame
    split_info: SplitInfo
    profiles: Profiles
    scores: dict[str, np.ndarray]
    names: dict[str, str]
    weight: float
    weight_search: dict[float, float]
    table: pd.DataFrame                  # every model x every K, test period
    seeds: pd.DataFrame                  # Recall@k_main and AP per model and seed
    explanation: dict
    runtime: dict[str, float]
    meta: dict = field(default_factory=dict)

    def main_table(self, k: int) -> pd.DataFrame:
        return self.table[self.table["K"] == k].set_index("model")


def prepare(settings: Settings, data: pd.DataFrame | None = None, log=print):
    data = build_dataset(settings, log=log) if data is None else data
    data = data.sort_values(["user", "day"]).reset_index(drop=True)
    validate_features(data)
    split, info = chronological_split(data, settings.split)
    data["split"] = split
    profiles = build_profiles(data, split == "train", settings.profile)
    data["cold_start"] = profiles.cold_start.to_numpy()
    return data, info, profiles


# LOF is slow on hundreds of thousands of rows; its seed variation is not part of the hypotheses
SEED_SKIP = {"lof"}


def _score_all(settings: Settings, data: pd.DataFrame, profiles: Profiles, seed: int,
               weight: float | None = None, reuse: dict[str, np.ndarray] | None = None, log=None):
    """Fit and score every detector. With `reuse`, deterministic detectors (and SEED_SKIP) keep their scores."""
    train = (data["split"] == "train").to_numpy()
    scores, names = {}, {}
    for det in build_detectors(settings.detectors):
        names[det.key] = det.name
        if reuse is not None and (not det.stochastic or det.key in SEED_SKIP):
            scores[det.key] = reuse[det.key]
            continue
        t = time.time()
        scores[det.key] = det.fit(profiles, train, seed).score(profiles)
        if log:
            log(f"  {det.name:<26} seed {seed}: {time.time() - t:.1f} s")
    a, b = settings.hybrid.components
    search: dict[float, float] = {}
    if weight is None:
        val = (data["split"] == "val").to_numpy()
        k = settings.evaluation.k_main
        weight, search = choose_weight(scores[a], scores[b], data["day"], settings.hybrid.weights,
                                       lambda h: budget_metrics(h, data, val, k)["recall"])
    scores[HYBRID_KEY] = hybrid(scores[a], scores[b], data["day"], weight)
    names[HYBRID_KEY] = HYBRID_NAME
    return scores, names, weight, search


def run_experiment(settings: Settings, data: pd.DataFrame | None = None, log=print) -> ExperimentResult:
    t0 = time.time()
    data, info, profiles = prepare(settings, data, log)
    log(summarize(data, data["split"]).to_string())
    t_prep = time.time() - t0

    ev = settings.evaluation
    seed0 = ev.seeds[0]
    t1 = time.time()
    scores, names, weight, search = _score_all(settings, data, profiles, seed0, log=log)
    t_score = time.time() - t1
    log(f"hybrid weight chosen on validation: {weight}  (Recall@{ev.k_main} on val: {search})")

    test = (data["split"] == "test").to_numpy()
    rows = []
    for key, s in scores.items():
        rank = ranking_metrics(s, data, test)
        for k in ev.k_list:
            m = budget_metrics(s, data, test, k)
            lo, hi = recall_ci(s, data, test, k, ev.n_boot) if k == ev.k_main else (np.nan, np.nan)
            delay = detection_delay(s, data, test, k) if k == ev.k_main else np.nan
            rows.append({"model": names[key], "key": key, "K": k, **m, "ci_low": lo, "ci_high": hi,
                         "delay_days": delay, **rank})
    table = pd.DataFrame(rows)

    seed_rows = []
    for seed in ev.seeds:
        s_scores = scores if seed == seed0 else _score_all(settings, data, profiles, seed, weight, scores, log)[0]
        for key, s in s_scores.items():
            if key in SEED_SKIP and seed != seed0:
                continue
            seed_rows.append({"model": names[key], "key": key, "seed": seed,
                              "recall": budget_metrics(s, data, test, ev.k_main)["recall"],
                              "AP": ranking_metrics(s, data, test)["AP"]})
    seeds = pd.DataFrame(seed_rows)

    queue = np.flatnonzero(top_k(scores[HYBRID_KEY], data["day"], test, ev.k_main))
    explanation = match_rate(explain_rows(queue, profiles, settings.explain.top_n), data)

    n_days = data["day"].nunique()
    runtime = {"prepare_s": round(t_prep, 1), "score_s": round(t_score, 1),
               "seconds_per_day": round((t_prep + t_score) / n_days, 3), "total_s": round(time.time() - t0, 1)}
    meta = {"dataset": settings.dataset, "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "user_days": len(data), "users": int(data["user"].nunique()), "days": int(n_days),
            "malicious_user_days": int(data["label"].sum()), "split": info.as_dict(),
            "split_summary": json.loads(summarize(data, data["split"]).to_json(orient="index", date_format="iso")),
            "cold_start_share": float(data["cold_start"].mean()), "k_main": ev.k_main, "seed": seed0,
            "n_seeds": len(ev.seeds)}
    return ExperimentResult(data, info, profiles, scores, names, weight, search, table, seeds,
                            explanation, runtime, meta)


def seed_summary(seeds: pd.DataFrame) -> pd.DataFrame:
    return (seeds.groupby(["key", "model"], sort=False)
            .agg(recall_mean=("recall", "mean"), recall_std=("recall", "std"),
                 recall_min=("recall", "min"), recall_max=("recall", "max"),
                 AP_mean=("AP", "mean"), AP_std=("AP", "std"))
            .reset_index().fillna({"recall_std": 0.0, "AP_std": 0.0}))


def save_results(result: ExperimentResult, settings: Settings) -> dict:
    out = settings.out_dir
    out.mkdir(parents=True, exist_ok=True)
    k = settings.evaluation.k_main
    result.table.to_csv(out / "results_all_K.csv", index=False)
    result.seeds.to_csv(out / "results_seeds.csv", index=False)
    summary = {
        "meta": result.meta,
        "hybrid": {"components": list(settings.hybrid.components), "weight": result.weight,
                   "validation_search": {str(w): r for w, r in result.weight_search.items()}},
        "main": json.loads(result.main_table(k).reset_index().to_json(orient="records")),
        "all_k": json.loads(result.table.to_json(orient="records")),
        "seeds": json.loads(seed_summary(result.seeds).to_json(orient="records")),
        "explanation": result.explanation,
        "runtime": result.runtime,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def format_summary(result: ExperimentResult, k: int) -> str:
    main = result.main_table(k)
    cols = ["recall", "ci_low", "ci_high", "precision", "hits", "positives", "insiders_caught",
            "false_alerts_per_day", "AP", "ROC_AUC"]
    seeds = seed_summary(result.seeds).set_index("model")[["recall_mean", "recall_std"]]
    lines = [f"TEST period, daily budget K={k}", main[cols].round(3).to_string(), "",
             f"Recall@{result.meta['k_main']} over seeds", seeds.round(3).to_string(), "",
             f"Explanation match rate: {result.explanation.get('match_rate', float('nan')):.1%} "
             f"of {result.explanation.get('detected_true_positives', 0)} detected malicious user-days"]
    if "global_if" in result.scores:
        g, h = main.loc["Global Isolation Forest", "recall"], main.loc[HYBRID_NAME, "recall"]
        lines.append(f"Hybrid / global IF Recall@{k} = {h / g:.2f}x" if g else "Global IF recall is 0")
    return "\n".join(lines)
