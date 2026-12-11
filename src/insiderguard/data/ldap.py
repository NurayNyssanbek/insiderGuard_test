"""Organisational context from the monthly LDAP snapshots (role, department).

Only pseudonymous attributes are kept: the user id, role and organisational units. Employee names and
e-mail addresses are dropped, in line with the data-minimisation constraints of the project.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

KEEP = ["user", "role", "functional_unit", "department", "team"]


def load_ldap(raw_path: str | Path) -> pd.DataFrame:
    """Last known role and units per user; empty frame if the release has no LDAP folder."""
    folder = Path(raw_path) / "LDAP"
    files = sorted(folder.glob("*.csv")) if folder.exists() else []
    if not files:
        return pd.DataFrame(columns=[*KEEP, "last_month"])
    parts = []
    for f in files:
        df = pd.read_csv(f, dtype=str).rename(columns={"user_id": "user"})
        df["last_month"] = f.stem
        parts.append(df[[c for c in [*KEEP, "last_month"] if c in df.columns]])
    ldap = pd.concat(parts).drop_duplicates("user", keep="last").reset_index(drop=True)
    for c in KEEP:
        if c not in ldap:
            ldap[c] = None
    return ldap[[*KEEP, "last_month"]]
