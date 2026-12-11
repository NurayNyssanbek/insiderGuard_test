"""SIEM-style rule baseline: count of known risk indicators on the day.

Shows what fixed rules achieve without any learning. Ties (many days hit the same rule count) are broken
by a tiny share of the global statistical score so the daily top-K is well defined.
"""

from __future__ import annotations

import numpy as np

from ..profiling import Profiles, top_mean
from .base import Detector

RULES = {
    "after-hours logon": lambda X: X["n_logon_ah"] > 0,
    "USB use": lambda X: X["n_usb"] > 0,
    "external email with attachment": lambda X: (X["n_email_ext"] > 0) & (X["n_email_att"] > 0),
    "web upload": lambda X: X["n_upload"] > 0,
    "job-search site": lambda X: X["n_job"] > 0,
    "cloud / leak site": lambda X: X["n_cloud"] > 0,
}


class RuleBaseline(Detector):
    key, name, family = "rules", "Rule baseline", "global"

    def score(self, profiles: Profiles) -> np.ndarray:
        X = profiles.X
        hits = sum(rule(X).astype(int) for rule in RULES.values())
        return hits.to_numpy(dtype="float64") + 1e-3 * top_mean(profiles.z_global)
