"""Build (or load from cache) the labelled user-day dataset for one release."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import Settings
from .labels import attach_labels, load_labels
from .raw_logs import build_features
from .synthetic import make_demo_data


def build_dataset(settings: Settings, force: bool = False, log=print) -> pd.DataFrame:
    """Features + labels as one Parquet table: user, day, 21 features, label, scenario."""
    out: Path = settings.features_path
    if out.exists() and not force:
        log(f"using cached features: {out}")
        return pd.read_parquet(out)
    raw = settings.raw_path
    if settings.dataset == "demo" and not (raw / "logon.csv").exists():
        log(f"generating synthetic demo data in {raw}")
        make_demo_data(raw)
    if not (raw / "logon.csv").exists():
        raise FileNotFoundError(f"raw logs not found in {raw}; see data/README.md")
    features = build_features(raw, settings.features, log=log)
    labels = load_labels(raw, settings.dataset)
    data = attach_labels(features, labels)
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out, index=False)
    log(f"saved {len(data):,} user-days, {int(data['label'].sum())} malicious -> {out}")
    return data
