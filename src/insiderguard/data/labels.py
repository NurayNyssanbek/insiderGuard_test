"""Ground-truth labels from the official CERT answers/ folder.

A user-day is malicious when any event listed in that insider's answer file falls on that day.
Labels are used only for choosing the hybrid weight on validation and for evaluation, never for fitting.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

DATE_RE = re.compile(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}")


def _same_release(value: object, dataset: str) -> bool:
    return str(value).lower().lstrip("r") == dataset.lower().lstrip("r")


def load_labels(raw_path: str | Path, dataset: str) -> pd.DataFrame:
    """Return DataFrame[user, day, scenario] with one row per malicious user-day."""
    answers = Path(raw_path) / "answers"
    if not answers.exists():
        raise FileNotFoundError(f"{answers} not found: extract answers.tar.bz2 into the release folder")
    insiders = pd.read_csv(answers / "insiders.csv")
    insiders = insiders[insiders["dataset"].map(lambda v: _same_release(v, dataset))]
    rows: list[tuple[str, pd.Timestamp, int]] = []
    for _, r in insiders.iterrows():
        for fp in answers.rglob(str(r["details"])):
            with open(fp, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    m = DATE_RE.search(line)
                    if m:
                        day = pd.to_datetime(m.group(0), format="%m/%d/%Y %H:%M:%S").normalize()
                        rows.append((str(r["user"]), day, int(r["scenario"])))
    labels = pd.DataFrame(rows, columns=["user", "day", "scenario"]).drop_duplicates(["user", "day"])
    return labels.reset_index(drop=True)


def attach_labels(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Add binary `label` and `scenario` (0 = benign) to the feature table."""
    out = features.merge(labels, on=["user", "day"], how="left")
    out["label"] = out["scenario"].notna().astype("int8")
    out["scenario"] = out["scenario"].fillna(0).astype("int8")
    unmatched = len(labels) - int(out["label"].sum())
    if unmatched:
        print(f"note: {unmatched} labelled user-days have no activity row in the logs")
    return out
