import numpy as np

from insiderguard.config import ProfileCfg
from insiderguard.data.schema import FEATURES
from insiderguard.profiling import build_profiles
from insiderguard.split import chronological_split


def test_split_is_chronological(dataset):
    split, info = chronological_split(dataset)
    days = dataset.groupby(split)["day"].agg(["min", "max"])
    assert days.loc["train", "max"] < info.val_start <= days.loc["val", "min"]
    assert days.loc["val", "max"] < info.test_start <= days.loc["test", "min"]
    assert set(split.unique()) == {"train", "val", "test"}


def test_profile_uses_no_future_data(dataset):
    """Changing a user's later days must not change the score of an earlier day."""
    split, _ = chronological_split(dataset)
    train = split == "train"
    base = build_profiles(dataset, train)
    user = dataset["user"].iloc[0]
    rows = dataset.index[dataset["user"] == user]
    mid = rows[len(rows) // 2]
    # only later, non-training rows change, so training statistics stay identical
    future = rows[(rows > mid) & ~train.loc[rows].to_numpy()]
    assert len(future) > 0
    changed = dataset.copy()
    changed.loc[future, FEATURES] = changed.loc[future, FEATURES] + 999
    after = build_profiles(changed, train)
    np.testing.assert_allclose(after.z_personal.loc[mid].to_numpy(), base.z_personal.loc[mid].to_numpy(), rtol=1e-5)


def test_profile_excludes_current_day(dataset):
    split, _ = chronological_split(dataset)
    cfg = ProfileCfg(window=30, min_days=7)
    p = build_profiles(dataset, split == "train", cfg)
    user_rows = dataset.index[dataset["user"] == dataset["user"].iloc[0]]
    i = user_rows[20]
    prev = p.X.loc[user_rows[:20]].tail(30)
    np.testing.assert_allclose(p.own_mean.loc[i].to_numpy(), prev.mean().to_numpy(), rtol=1e-4)


def test_cold_start_falls_back_to_global(dataset):
    split, _ = chronological_split(dataset)
    p = build_profiles(dataset, split == "train", ProfileCfg(window=30, min_days=7))
    first_days = dataset.groupby("user").head(7).index
    assert p.cold_start.loc[first_days].all()
    np.testing.assert_allclose(p.z_personal.loc[first_days].to_numpy(), p.z_global.loc[first_days].to_numpy())
    assert not p.z_personal.isna().any().any()
