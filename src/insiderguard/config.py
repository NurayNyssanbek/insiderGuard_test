"""Typed configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


@dataclass
class Paths:
    raw_dir: str = "data/raw"
    features: str = "data/features"
    outputs: str = "outputs"


@dataclass
class FeatureCfg:
    chunk_size: int = 2_000_000
    work_hours: tuple[int, int] = (8, 18)
    internal_domain: str = "dtaa.com"


@dataclass
class SplitCfg:
    train: float = 0.6
    val: float = 0.2
    test: float = 0.2


@dataclass
class ProfileCfg:
    window: int = 30
    min_days: int = 7
    sd_smoothing: float = 1.0


@dataclass
class IForestCfg:
    n_estimators: int = 200
    max_samples: int = 2048
    max_fit_rows: int = 300_000


@dataclass
class LofCfg:
    enabled: bool = True
    n_neighbors: int = 20
    max_fit_rows: int = 50_000


@dataclass
class DetectorCfg:
    iforest: IForestCfg = field(default_factory=IForestCfg)
    lof: LofCfg = field(default_factory=LofCfg)


@dataclass
class HybridCfg:
    components: tuple[str, str] = ("personal_stat", "profile_if")
    weights: tuple[float, ...] = (0.25, 0.5, 0.75)


@dataclass
class EvalCfg:
    k_list: tuple[int, ...] = (5, 10, 20, 50, 100)
    k_main: int = 10
    seeds: tuple[int, ...] = (42, 1, 2, 3, 4)
    n_boot: int = 1000


@dataclass
class ExplainCfg:
    top_n: int = 3


@dataclass
class Settings:
    dataset: str = "r5.2"
    paths: Paths = field(default_factory=Paths)
    features: FeatureCfg = field(default_factory=FeatureCfg)
    split: SplitCfg = field(default_factory=SplitCfg)
    profile: ProfileCfg = field(default_factory=ProfileCfg)
    detectors: DetectorCfg = field(default_factory=DetectorCfg)
    hybrid: HybridCfg = field(default_factory=HybridCfg)
    evaluation: EvalCfg = field(default_factory=EvalCfg)
    explain: ExplainCfg = field(default_factory=ExplainCfg)

    # ---- derived paths -------------------------------------------------
    def _abs(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else ROOT / path

    @property
    def raw_path(self) -> Path:
        """Folder of the extracted release, e.g. data/raw/r5.2."""
        return self._abs(self.paths.raw_dir) / self.dataset

    @property
    def features_path(self) -> Path:
        return self._abs(self.paths.features) / f"userday_{self.dataset}.parquet"

    @property
    def out_dir(self) -> Path:
        return self._abs(self.paths.outputs) / self.dataset


def _build(cls: type, data: dict[str, Any] | None):
    """Recursively build a dataclass from a dict, ignoring unknown keys."""
    data = data or {}
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        default = cls.__dataclass_fields__[f.name].default_factory  # type: ignore[attr-defined]
        if callable(default) and is_dataclass(default()):
            kwargs[f.name] = _build(type(default()), value)
        elif isinstance(value, list):
            kwargs[f.name] = tuple(value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def load_settings(path: str | Path | None = None, **overrides: Any) -> Settings:
    """Load settings from YAML (default: configs/default.yaml); keyword overrides win."""
    path = Path(path) if path else DEFAULT_CONFIG
    data: dict[str, Any] = {}
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    settings = _build(Settings, data)
    for key, value in overrides.items():
        if value is not None:
            setattr(settings, key, value)
    return settings
