"""Detector registry."""

from __future__ import annotations

from ..config import DetectorCfg
from .base import Detector
from .iforest import GlobalIForest, ProfileIForest
from .statistical import GlobalStatistical, PersonalStatistical


def build_detectors(cfg: DetectorCfg | None = None) -> list[Detector]:
    """All detectors in report order (baselines first, profile-aware versions after)."""
    cfg = cfg or DetectorCfg()
    detectors: list[Detector] = [
        GlobalStatistical(),
        PersonalStatistical(),
        GlobalIForest(cfg.iforest),
        ProfileIForest(cfg.iforest),
    ]
    return detectors


__all__ = ["Detector", "build_detectors", "GlobalStatistical", "PersonalStatistical",
           "GlobalIForest", "ProfileIForest"]
