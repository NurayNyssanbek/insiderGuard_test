"""Local Outlier Factor: a density-based detector from a different family than the tree ensembles.

Fitted in novelty mode on a sample of training user-days (LOF is quadratic in the fit size), on the same
log-scaled, standardised raw features as the global Isolation Forest.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from ..config import LofCfg
from ..profiling import Profiles
from .base import Detector, train_sample


class GlobalLOF(Detector):
    key, name, family = "lof", "LOF", "global"
    stochastic = True

    def __init__(self, cfg: LofCfg | None = None):
        self.cfg = cfg or LofCfg()
        self.scaler: StandardScaler | None = None
        self.model: LocalOutlierFactor | None = None

    @staticmethod
    def _view(profiles: Profiles) -> np.ndarray:
        return np.log1p(profiles.X.clip(lower=0).to_numpy(dtype="float32"))

    def fit(self, profiles: Profiles, train: np.ndarray, seed: int = 0) -> GlobalLOF:
        M = self._view(profiles)
        rows = train_sample(train, self.cfg.max_fit_rows, seed)
        self.scaler = StandardScaler().fit(M[rows])
        self.model = LocalOutlierFactor(n_neighbors=self.cfg.n_neighbors, novelty=True, n_jobs=-1)
        self.model.fit(self.scaler.transform(M[rows]))
        return self

    def score(self, profiles: Profiles) -> np.ndarray:
        if self.model is None or self.scaler is None:
            raise RuntimeError("fit() first")
        return -self.model.score_samples(self.scaler.transform(self._view(profiles)))
