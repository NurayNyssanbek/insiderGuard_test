from insiderguard.config import load_settings


def test_default_config_loads():
    s = load_settings()
    assert s.dataset == "r5.2"
    assert abs(s.split.train + s.split.val + s.split.test - 1.0) < 1e-9
    assert s.profile.window >= s.profile.min_days
    assert s.evaluation.k_main in s.evaluation.k_list


def test_overrides_and_paths():
    s = load_settings(dataset="demo")
    assert s.dataset == "demo"
    assert s.raw_path.name == "demo"
    assert s.features_path.name == "userday_demo.parquet"
    assert s.out_dir.name == "demo"
