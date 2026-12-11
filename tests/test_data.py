import pandas as pd
import pytest

from insiderguard.data.build import build_dataset
from insiderguard.data.schema import COUNT_FEATURES, FEATURES
from insiderguard.data.validate import DataValidationError, sha256_file, validate_features, verify_checksums


def test_feature_table_shape(dataset):
    assert list(dataset.columns[:2]) == ["user", "day"]
    assert set(FEATURES) <= set(dataset.columns)
    assert not dataset.duplicated(["user", "day"]).any()
    assert dataset[COUNT_FEATURES].notna().all().all()
    assert (dataset[COUNT_FEATURES] >= 0).all().all()


def test_labels_found_for_insiders(dataset):
    assert dataset["label"].sum() > 0
    assert set(dataset.loc[dataset.label == 1, "scenario"].unique()) <= {1, 2, 4}
    assert dataset.loc[dataset.label == 0, "scenario"].eq(0).all()


def test_insider_days_look_anomalous(dataset):
    usb_mal = dataset[(dataset.scenario == 1)]["n_file_usb"].mean()
    usb_norm = dataset[dataset.label == 0]["n_file_usb"].mean()
    assert usb_mal > 5 * usb_norm


def test_validation_accepts_clean_table(dataset):
    validate_features(dataset)


@pytest.mark.parametrize("breakage", ["duplicate", "negative", "label"])
def test_validation_rejects_broken_tables(dataset, breakage):
    bad = dataset.head(200).copy()
    if breakage == "duplicate":
        bad = pd.concat([bad, bad.head(1)])
    elif breakage == "negative":
        bad.loc[bad.index[0], "n_usb"] = -1
    else:
        bad.loc[bad.index[0], "label"] = 2
    with pytest.raises(DataValidationError):
        validate_features(bad)


def test_checksums(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"insider")
    (tmp_path / "sums").write_text(f"{sha256_file(f)}  a.bin\n0000  missing.bin\n")
    assert verify_checksums(tmp_path / "sums", tmp_path) == {"a.bin": True, "missing.bin": False}


def test_build_dataset_caches(settings):
    first = build_dataset(settings, log=lambda _: None)
    assert settings.features_path.exists()
    second = build_dataset(settings, log=lambda _: None)
    pd.testing.assert_frame_equal(first, second)
