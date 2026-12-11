"""Isolation Forest on two views of the same user-day.

* Global IF: log-scaled raw features, i.e. compares a user-day with the whole organisation.
* Profile IF: personal z-scores, i.e. isolates days that are unusual *for that user*.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from ..config import IForestCfg
from ..profiling import Profiles
from .base import Detector, train_sample


def _raw_view(profiles: Profiles) -> np.ndarray:
    return np.log1p(profiles.X.clip(lower=0).to_numpy(dtype="float32"))


def _personal_view(profiles: Profiles) -> np.ndarray:
    return np.nan_to_num(np.clip(profiles.z_personal.to_numpy(dtype="float32"), -50, 50))


class _IForest(Detector):
    stochastic = True

    def __init__(self, cfg: IForestCfg | None = None):
        self.cfg = cfg or IForestCfg()
        self.model: IsolationForest | None = None

    def view(self, profiles: Profiles) -> np.ndarray:  # pragma: no cover - overridden
        raise NotImplementedError

    def fit(self, profiles: Profiles, train: np.ndarray, seed: int = 0) -> _IForest:
        M = self.view(profiles)
        rows = train_sample(train, self.cfg.max_fit_rows, seed)
        self.model = IsolationForest(n_estimators=self.cfg.n_estimators,
                                     max_samples=min(self.cfg.max_samples, len(rows)),
                                     random_state=seed, n_jobs=-1)
        self.model.fit(M[rows])
        return self

    def score(self, profiles: Profiles) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("fit() first")
        return -self.model.score_samples(self.view(profiles))


class GlobalIForest(_IForest):
    key, name, family = "global_if", "Global Isolation Forest", "global"

    def view(self, profiles: Profiles) -> np.ndarray:
        return _raw_view(profiles)


class ProfileIForest(_IForest):
    key, name, family = "profile_if", "IF + profile", "personal"

    def view(self, profiles: Profiles) -> np.ndarray:
        return _personal_view(profiles)
