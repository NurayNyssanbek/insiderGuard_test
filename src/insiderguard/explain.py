"""Alert explanations: the features that deviate most from the user's own norm.

For a user-day with a personal baseline, each reason reads "value today vs own 30-day mean, z = ...".
Cold-start user-days are explained against the organisation's training-period norm instead.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .data.schema import DOMAIN, NICE, SCENARIO_FEATURES
from .profiling import Profiles


def explain_row(i: int, profiles: Profiles, top_n: int = 3) -> list[dict]:
    cold = bool(profiles.cold_start.iat[i])
    z = profiles.z_personal.iloc[i]
    reasons = []
    for feature in z.nlargest(top_n).index:
        if cold:
            norm, spread, basis = profiles.global_mean[feature], profiles.global_std[feature], "organisation"
        else:
            norm, spread, basis = profiles.own_mean.at[i, feature], profiles.own_std.at[i, feature], "own"
        value = float(profiles.X.at[i, feature])
        norm = float(norm)
        reasons.append({
            "feature": feature,
            "label": NICE[feature],
            "domain": DOMAIN[feature],
            "value": round(value, 2),
            "norm": round(norm, 2),
            "spread": round(float(spread), 2),
            "ratio": round(value / norm, 1) if norm >= 0.5 else None,
            "z": round(float(z[feature]), 1),
            "z_global": round(float(profiles.z_global.at[i, feature]), 1),
            "basis": basis,
        })
    return reasons


def explain_rows(rows: Iterable[int], profiles: Profiles, top_n: int = 3) -> dict[int, list[dict]]:
    return {int(i): explain_row(int(i), profiles, top_n) for i in rows}


def to_text(reasons: list[dict]) -> str:
    return "; ".join(f"{r['label']}: {r['value']:g} vs usual {r['norm']:g} (z={r['z']})" for r in reasons)


def matches_scenario(reasons: list[dict], scenario: int) -> bool:
    """True when at least one explanation feature is characteristic of the true scenario."""
    return bool({r["feature"] for r in reasons} & SCENARIO_FEATURES.get(int(scenario), set()))


def match_rate(explanations: dict[int, list[dict]], data: pd.DataFrame) -> dict[str, float]:
    """Share of detected malicious user-days whose explanation matches their scenario (hypothesis H3)."""
    tp = [i for i in explanations if data.at[i, "label"] == 1]
    if not tp:
        return {"match_rate": float("nan"), "detected_true_positives": 0}
    ok = [matches_scenario(explanations[i], data.at[i, "scenario"]) for i in tp]
    per = pd.Series(ok, index=data.loc[tp, "scenario"].to_numpy()).groupby(level=0).mean()
    return {"match_rate": float(np.mean(ok)), "detected_true_positives": len(tp),
            "by_scenario": {int(k): float(v) for k, v in per.items()}}
