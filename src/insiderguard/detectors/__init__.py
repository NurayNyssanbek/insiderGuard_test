"""Detector registry."""

from __future__ import annotations

from ..config import DetectorCfg
from .base import Detector
from .iforest import GlobalIForest, ProfileIForest
from .lof import GlobalLOF
from .rules import RuleBaseline
from .statistical import GlobalStatistical, PersonalStatistical


def build_detectors(cfg: DetectorCfg | None = None) -> list[Detector]:
    """All detectors in report order (baselines first, profile-aware versions after)."""
    cfg = cfg or DetectorCfg()
    detectors: list[Detector] = [
        RuleBaseline(),
        GlobalStatistical(),
        PersonalStatistical(),
        GlobalIForest(cfg.iforest),
        ProfileIForest(cfg.iforest),
    ]
    if cfg.lof.enabled:
        detectors.insert(4, GlobalLOF(cfg.lof))
    return detectors


__all__ = ["Detector", "build_detectors", "RuleBaseline", "GlobalStatistical", "PersonalStatistical",
           "GlobalIForest", "GlobalLOF", "ProfileIForest"]
