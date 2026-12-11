"""Common interface of all detectors.

A detector is unsupervised: `fit` sees only training-period rows and never the labels;
`score` returns one anomaly score per row (higher = more suspicious).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..profiling import Profiles


class Detector(ABC):
    #: stable identifier used in files and the API
    key: str = ""
    #: display name used in reports and the UI
    name: str = ""
    #: "global" (population norm) or "personal" (own baseline)
    family: str = "global"
    #: True when the score depends on the random seed
    stochastic: bool = False

    def fit(self, profiles: Profiles, train: np.ndarray, seed: int = 0) -> Detector:
        return self

    @abstractmethod
    def score(self, profiles: Profiles) -> np.ndarray:
        """Return an anomaly score per row of `profiles.X`."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(key={self.key!r})"


def train_sample(train: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    """Row indices of the training period, subsampled to at most max_rows."""
    rows = np.flatnonzero(train)
    if len(rows) > max_rows:
        rows = np.random.default_rng(seed).choice(rows, max_rows, replace=False)
    return np.sort(rows)
