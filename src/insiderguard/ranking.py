"""Daily ranking: per-day normalisation, the hybrid score and the top-K alert queue."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd


def day_rank(score: np.ndarray, day: pd.Series) -> np.ndarray:
    """Percentile rank of each score within its day (0..1]; makes detectors with different scales comparable."""
    return pd.Series(score, index=day.index).groupby(day.to_numpy()).rank(pct=True).to_numpy()


def hybrid(score_a: np.ndarray, score_b: np.ndarray, day: pd.Series, w: float) -> np.ndarray:
    """w * rank(a) + (1 - w) * rank(b), ranks taken within each day."""
    return w * day_rank(score_a, day) + (1 - w) * day_rank(score_b, day)


def daily_rank(score: np.ndarray, day: pd.Series, mask: np.ndarray | None = None) -> pd.Series:
    """1 = most suspicious user-day of that day. Rows outside `mask` get NaN."""
    s = pd.Series(score, index=day.index, dtype="float64")
    if mask is not None:
        s = s.where(mask)
    return s.groupby(day.to_numpy()).rank(ascending=False, method="first")


def top_k(score: np.ndarray, day: pd.Series, mask: np.ndarray, k: int) -> np.ndarray:
    """Boolean array: True for the k highest-scoring rows of each day inside `mask`."""
    r = daily_rank(score, day, mask)
    return (r <= k).to_numpy()


def choose_weight(score_a: np.ndarray, score_b: np.ndarray, day: pd.Series, weights: Sequence[float],
                  objective: Callable[[np.ndarray], float]) -> tuple[float, dict[float, float]]:
    """Pick the weight that maximises `objective(hybrid_score)`; call it with validation-only objectives."""
    results = {float(w): float(objective(hybrid(score_a, score_b, day, w))) for w in weights}
    best = max(results, key=lambda w: (results[w], -abs(w - 0.5)))  # ties -> closest to 0.5
    return best, results
