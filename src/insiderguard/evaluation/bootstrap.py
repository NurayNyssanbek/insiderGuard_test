"""Bootstrap confidence intervals for Recall@K, resampling whole days."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..ranking import top_k


def recall_ci(score: np.ndarray, data: pd.DataFrame, mask: np.ndarray, k: int,
              n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile CI of Recall@K; days are the resampling unit because alerts are budgeted per day."""
    sel = top_k(score, data["day"], mask, k)
    y = data["label"].to_numpy()
    day = data["day"].to_numpy()
    pos = pd.Series(y[mask], index=day[mask]).groupby(level=0).sum()
    hits = pd.Series(y[sel], index=day[sel]).groupby(level=0).sum().reindex(pos.index, fill_value=0)
    if pos.sum() == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pos), (n_boot, len(pos)))
    r = hits.to_numpy()[idx].sum(1) / np.maximum(pos.to_numpy()[idx].sum(1), 1)
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(r, [a, 100 - a])
    return float(lo), float(hi)
