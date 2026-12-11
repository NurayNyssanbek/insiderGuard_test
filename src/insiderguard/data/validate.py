"""Data validation: checksums of downloaded archives and sanity checks of the feature table."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .schema import COUNT_FEATURES, FEATURES, HOUR_FEATURES, ID_COLUMNS, LABEL_COLUMNS


class DataValidationError(ValueError):
    """Raised when the feature table breaks an invariant the pipeline relies on."""


def sha256_file(path: str | Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(block):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(checksum_file: str | Path, base_dir: str | Path) -> dict[str, bool]:
    """Check files listed as '<sha256>  <name>' lines; returns {name: ok}. Missing files count as failed."""
    results: dict[str, bool] = {}
    base = Path(base_dir)
    for line in Path(checksum_file).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, name = line.split(maxsplit=1)
        path = base / name.strip().lstrip("*")
        results[name] = path.exists() and sha256_file(path) == digest.lower()
    return results


def validate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raise DataValidationError on the first broken invariant; return df unchanged otherwise."""
    missing = [c for c in [*ID_COLUMNS, *FEATURES, *LABEL_COLUMNS] if c not in df.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")
    if leak := (set(ID_COLUMNS) | set(LABEL_COLUMNS)) & set(FEATURES):
        raise DataValidationError(f"identifiers or labels used as features: {sorted(leak)}")
    if df.duplicated(ID_COLUMNS).any():
        raise DataValidationError(f"{int(df.duplicated(ID_COLUMNS).sum())} duplicate (user, day) keys")
    if not pd.api.types.is_datetime64_any_dtype(df["day"]):
        raise DataValidationError("column 'day' must be a datetime")
    counts = df[COUNT_FEATURES]
    if counts.isna().any().any():
        raise DataValidationError(f"NaN in count features: {counts.columns[counts.isna().any()].tolist()}")
    if (counts < 0).any().any():
        raise DataValidationError(f"negative values in: {counts.columns[(counts < 0).any()].tolist()}")
    hours = df[HOUR_FEATURES]
    if ((hours < 0) | (hours > 24)).any().any():
        raise DataValidationError("hour features outside [0, 24]")
    if not set(df["label"].unique()) <= {0, 1}:
        raise DataValidationError("label must be binary")
    if ((df["label"] == 1) != (df["scenario"] > 0)).any():
        raise DataValidationError("label and scenario disagree")
    return df
