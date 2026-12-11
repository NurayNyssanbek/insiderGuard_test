"""Strictly chronological train / validation / test split by calendar day."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SplitCfg


@dataclass(frozen=True)
class SplitInfo:
    val_start: pd.Timestamp
    test_start: pd.Timestamp

    def as_dict(self) -> dict[str, str]:
        return {"val_start": str(self.val_start.date()), "test_start": str(self.test_start.date())}


def chronological_split(df: pd.DataFrame, cfg: SplitCfg | None = None) -> tuple[pd.Series, SplitInfo]:
    """Label each row train/val/test by its day; every val day is after every train day, and so on."""
    cfg = cfg or SplitCfg()
    days = np.sort(df["day"].unique())
    if len(days) < 3:
        raise ValueError("need at least 3 distinct days to split")
    i1 = int(len(days) * cfg.train)
    i2 = int(len(days) * (cfg.train + cfg.val))
    b1, b2 = pd.Timestamp(days[i1]), pd.Timestamp(days[i2])
    split = pd.Series(np.where(df["day"] < b1, "train", np.where(df["day"] < b2, "val", "test")),
                      index=df.index, name="split")
    return split, SplitInfo(b1, b2)


def summarize(df: pd.DataFrame, split: pd.Series) -> pd.DataFrame:
    """Per-part day range, size and number of malicious user-days."""
    g = df.groupby(split)
    out = pd.DataFrame({
        "first_day": g["day"].min().dt.date,
        "last_day": g["day"].max().dt.date,
        "days": g["day"].nunique(),
        "user_days": g.size(),
        "malicious": g["label"].sum() if "label" in df else 0,
    })
    if "label" in df:
        out["rate"] = (out["malicious"] / out["user_days"]).round(5)
    return out.reindex(["train", "val", "test"])
