"""Statistical scores: mean of the three strongest positive deviations.

The same aggregation is applied to the global z (deviation from the organisation) and to the personal z
(deviation from the user's own previous 30 active days), so the pair isolates the effect of the profile.
"""

from __future__ import annotations

import numpy as np

from ..profiling import Profiles, top_mean
from .base import Detector


class GlobalStatistical(Detector):
    key, name, family = "global_stat", "Global statistical", "global"

    def score(self, profiles: Profiles) -> np.ndarray:
        return top_mean(profiles.z_global)


class PersonalStatistical(Detector):
    key, name, family = "personal_stat", "Personal statistical", "personal"

    def score(self, profiles: Profiles) -> np.ndarray:
        return top_mean(profiles.z_personal)
