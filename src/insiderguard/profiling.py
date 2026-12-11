"""Global and personal behavioral norms.

* Global norm: z-score against the whole training population.
* Personal norm: z-score against the same user's previous `window` active days (current day excluded),
  available once the user has `min_days` of history; otherwise the row falls back to the global z (cold start).

Every statistic is computed from the past or from the training period only, so no future data leaks in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ProfileCfg
from .data.schema import FEATURES, HOUR_FEATURES


@dataclass
class Profiles:
    X: pd.DataFrame          # features after imputation
    z_global: pd.DataFrame   # (x - train mean) / train std
    z_personal: pd.DataFrame  # personal z, global z for cold-start rows
    own_mean: pd.DataFrame   # personal baseline mean (NaN for cold start)
    own_std: pd.DataFrame    # personal baseline std (NaN for cold start)
    cold_start: pd.Series    # True where the personal baseline was not available
    global_mean: pd.Series
    global_std: pd.Series


def impute_hours(df: pd.DataFrame, train: pd.Series) -> pd.DataFrame:
    """Fill hour features on days without logons with the training-period median."""
    X = df[FEATURES].copy()
    med = X.loc[train, HOUR_FEATURES].median()
    X[HOUR_FEATURES] = X[HOUR_FEATURES].fillna(med)
    return X


Z_CLIP = 50.0  # features that never occur in training (std ~ 0) would otherwise explode


def global_z(X: pd.DataFrame, train: pd.Series) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    mean, std = X[train].mean(), X[train].std().fillna(0) + 1e-6
    z = ((X - mean) / std).clip(-Z_CLIP, Z_CLIP)
    return z.astype("float32"), mean, std


def personal_z(df: pd.DataFrame, X: pd.DataFrame, cfg: ProfileCfg) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Personal z-scores. `df` must be sorted by (user, day) with a RangeIndex aligned to X."""
    prev = X.groupby(df["user"], sort=False).shift(1)  # only days before the current one
    roll = prev.groupby(df["user"], sort=False).rolling(cfg.window, min_periods=cfg.min_days)
    mean = roll.mean().reset_index(level=0, drop=True).sort_index()
    std = roll.std().reset_index(level=0, drop=True).sort_index()
    z = (X - mean) / (std + cfg.sd_smoothing)
    return z.astype("float32"), mean.astype("float32"), std.astype("float32")


def build_profiles(df: pd.DataFrame, train: pd.Series, cfg: ProfileCfg | None = None) -> Profiles:
    cfg = cfg or ProfileCfg()
    if not df.index.equals(pd.RangeIndex(len(df))):
        raise ValueError("df must have a RangeIndex (call reset_index)")
    if not df[["user", "day"]].equals(df.sort_values(["user", "day"])[["user", "day"]].reset_index(drop=True)):
        raise ValueError("df must be sorted by (user, day)")
    X = impute_hours(df, train)
    zg, gmean, gstd = global_z(X, train)
    zp, own_mean, own_std = personal_z(df, X, cfg)
    cold = zp.isna().any(axis=1)
    zp = zp.copy()
    zp.loc[cold] = zg.loc[cold]
    return Profiles(X=X, z_global=zg, z_personal=zp, own_mean=own_mean, own_std=own_std,
                    cold_start=cold, global_mean=gmean, global_std=gstd)


def top_mean(Z: pd.DataFrame, n: int = 3) -> np.ndarray:
    """Mean of the n largest positive deviations per row: a simple, explainable anomaly score."""
    v = np.sort(np.clip(Z.to_numpy(dtype="float32"), 0, None), axis=1)[:, -n:]
    return v.mean(axis=1)
