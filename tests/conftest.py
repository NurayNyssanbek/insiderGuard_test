"""Shared fixtures: a small synthetic CERT-format release, built once per test session."""

from __future__ import annotations

import pandas as pd
import pytest

from insiderguard.config import load_settings
from insiderguard.data.labels import attach_labels, load_labels
from insiderguard.data.raw_logs import build_features
from insiderguard.data.synthetic import make_demo_data


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("raw") / "demo"
    make_demo_data(path, n_users=60, n_days=150, seed=1)
    return path


@pytest.fixture(scope="session")
def dataset(raw_dir) -> pd.DataFrame:
    features = build_features(raw_dir, log=lambda _: None)
    return attach_labels(features, load_labels(raw_dir, "demo"))


@pytest.fixture()
def settings(tmp_path, raw_dir):
    s = load_settings(dataset="demo")
    s.paths.raw_dir = str(raw_dir.parent)
    s.paths.features = str(tmp_path / "features")
    s.paths.outputs = str(tmp_path / "outputs")
    s.evaluation.seeds = (42, 1)
    s.evaluation.n_boot = 100
    s.detectors.lof.max_fit_rows = 2000
    return s


@pytest.fixture(scope="session")
def exported(tmp_path_factory, raw_dir):
    """Run the whole pipeline once on the synthetic data; returns (settings, result)."""
    from insiderguard.pipeline import run

    base = tmp_path_factory.mktemp("run")
    s = load_settings(dataset="demo")
    s.paths.raw_dir = str(raw_dir.parent)
    s.paths.features = str(base / "features")
    s.paths.outputs = str(base / "outputs")
    s.evaluation.seeds = (42, 1)
    s.evaluation.n_boot = 100
    s.detectors.lof.max_fit_rows = 2000
    result = run(s, log=lambda _: None)
    return s, result
