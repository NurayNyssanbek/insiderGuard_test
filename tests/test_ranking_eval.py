import json

import numpy as np
import pandas as pd

from insiderguard.evaluation.experiment import HYBRID_KEY
from insiderguard.ranking import choose_weight, day_rank, hybrid, top_k


def _toy():
    day = pd.Series(pd.to_datetime(["2010-01-01"] * 4 + ["2010-01-02"] * 3))
    score = np.array([0.1, 0.9, 0.5, 0.3, 2.0, 1.0, 3.0])
    return day, score


def test_day_rank_is_within_day():
    day, score = _toy()
    r = day_rank(score, day)
    assert r[1] == 1.0 and r[6] == 1.0
    assert ((r > 0) & (r <= 1)).all()


def test_top_k_respects_daily_budget():
    day, score = _toy()
    sel = top_k(score, day, np.ones(7, bool), 2)
    assert sel.tolist() == [False, True, True, False, True, False, True]
    masked = top_k(score, day, np.array([True] * 4 + [False] * 3), 2)
    assert masked[4:].sum() == 0


def test_hybrid_weight_extremes_follow_components():
    day, score = _toy()
    other = -score
    assert np.allclose(hybrid(score, other, day, 1.0), day_rank(score, day))
    assert np.allclose(hybrid(score, other, day, 0.0), day_rank(other, day))
    best, res = choose_weight(score, other, day, [0.25, 0.5, 0.75], lambda h: h[1])
    assert best == 0.75 and set(res) == {0.25, 0.5, 0.75}


def test_experiment_metrics_are_sane(exported):
    s, result = exported
    t = result.table
    assert set(t["K"]) == set(s.evaluation.k_list)
    assert t["recall"].between(0, 1).all() and t["precision"].between(0, 1).all()
    main = result.main_table(s.evaluation.k_main)
    assert (main["ci_low"] <= main["recall"] + 1e-9).all() and (main["recall"] <= main["ci_high"] + 1e-9).all()
    test_days = result.data.loc[result.data["split"] == "test", "day"].nunique()
    assert (main["alerts"] <= s.evaluation.k_main * test_days).all()
    assert result.weight in s.hybrid.weights
    # labels never reach the detectors: the hybrid is a function of the two component scores only
    a, b = s.hybrid.components
    np.testing.assert_allclose(result.scores[HYBRID_KEY],
                               hybrid(result.scores[a], result.scores[b], result.data["day"], result.weight))


def test_exported_files(exported):
    s, result = exported
    out = s.out_dir
    for name in ["scores.parquet", "alerts.parquet", "users.parquet", "norms.json", "meta.json", "results.json"]:
        assert (out / name).exists(), name
    alerts = pd.read_parquet(out / "alerts.parquet")
    assert alerts.groupby("day")["rank"].max().max() <= 20
    assert not (alerts["split"] == "train").any()
    reasons = json.loads(alerts["reasons"].iloc[0])
    assert len(reasons) == s.explain.top_n and {"feature", "value", "norm", "z"} <= set(reasons[0])
    results = json.loads((out / "results.json").read_text())
    assert {"meta", "main", "all_k", "seeds", "explanation", "hybrid"} <= set(results)
