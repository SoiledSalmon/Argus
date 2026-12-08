import matplotlib; matplotlib.use("Agg")
import numpy as np
import pytest
import torch

from radar.sar.synth import CLASS_NAMES, FOE, make_clean, apply_speckle


def test_classes_and_foe():
    assert len(CLASS_NAMES) == 10 and FOE == {"T62", "T72", "ZSU234", "2S1", "BMP2"}


def test_clean_chip_shape_range_determinism():
    lab, asp = np.arange(10), np.zeros(10)
    a = make_clean(lab, asp, np.random.default_rng(0))
    assert a.shape == (10, 64, 64) and a.dtype == np.float32 and a.min() >= 0 and a.max() <= 1
    assert np.array_equal(a, make_clean(lab, asp, np.random.default_rng(0)))


def test_classes_differ_at_same_aspect():
    a = make_clean(np.arange(10), np.zeros(10), np.random.default_rng(0))
    d = [np.abs(a[i] - a[j]).mean() for i in range(10) for j in range(i + 1, 10)]
    assert min(d) > 0.01


def test_speckle_zero_is_identity_and_grows():
    c = make_clean(np.arange(10), np.zeros(10), np.random.default_rng(0))
    assert np.array_equal(apply_speckle(c, 0.0, np.random.default_rng(1)), c)
    e = [np.abs(apply_speckle(c, s, np.random.default_rng(1)) - c).mean() for s in (0.25, 0.5, 1.0)]
    assert e[0] < e[1] < e[2]
    hi = apply_speckle(c, 1.0, np.random.default_rng(1))
    assert np.isfinite(hi).all() and hi.min() >= 0 and hi.max() <= 1


from radar.sar.features import sar_features
from radar.sar.cnn import SarCNN


def test_features_per_sample_and_finite():
    c = make_clean(np.arange(10), np.zeros(10), np.random.default_rng(0))
    F = sar_features(c)
    assert F.shape[0] == 10 and F.dtype == np.float32 and np.isfinite(F).all()
    assert np.allclose(sar_features(c[3:4])[0], F[3])


def test_cnn_logits_shape():
    assert tuple(SarCNN(10)(torch.zeros(2, 1, 64, 64)).shape) == (2, 10)


from radar.sar import SarData


def test_load_metadata_and_clean_copies():
    b = SarData().load("synthetic", seed=0)
    assert b.class_names == CLASS_NAMES and b.foe_classes == FOE
    assert set(b.meta_test) >= {"aspect_deg", "depression_deg"}
    assert (b.meta_test["depression_deg"] == 15).all()
    assert np.abs(b.X_test - b.X_test_clean).mean() > 0


def test_perturb_single_sample():
    b = SarData().load("synthetic", seed=0)
    assert SarData().perturb(b.X_test_clean[:1], 0.5, seed=3).shape == (1, 64, 64)


def test_cnn_input_is_log_standardised_per_chip():
    b = SarData().load("synthetic", seed=0)
    Xc = SarData().to_cnn_input(b.X_test[:5])
    assert Xc.shape == (5, 1, 64, 64) and np.isfinite(Xc).all()
    assert np.allclose(Xc.mean((1, 2, 3)), 0, atol=1e-4) and np.allclose(Xc.std((1, 2, 3)), 1, atol=1e-3)
    assert np.allclose(SarData().to_cnn_input(b.X_test[2:3])[0], Xc[2])  # per chip, not per batch


# ---- real source: Kaggle MSTAR (D13) ----
from fixtures_data import make_kaggle_tree
from radar.sar.real import KAGGLE_CLASSES, KAGGLE_FOE


@pytest.fixture
def kaggle_env(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_DATA", str(tmp_path))
    make_kaggle_tree(tmp_path / "mstar_kaggle8")
    return tmp_path


def test_kaggle_dedup_and_slicy_dropped(kaggle_env):
    b = SarData().load("mstar_kaggle", seed=0)
    assert b.class_names == KAGGLE_CLASSES and "SLICY" not in b.class_names and b.foe_classes == KAGGLE_FOE
    assert len(b.y_train) + len(b.y_test) == 7 * 8            # copies, SLICY and the corrupt file excluded
    assert b.X_train.shape[1:] == (64, 64) and b.X_train.dtype == np.float32
    assert 0 <= b.X_train.min() and b.X_train.max() <= 1 and b.X_test_clean is None
    assert set(np.unique(b.y_test)) == set(range(7))


def test_kaggle_skips_corrupt_file(kaggle_env):
    with pytest.warns(UserWarning, match="bad.JPG"):
        b = SarData().load("mstar_kaggle", seed=0)
    assert "skipped 1" in b.source_note


def test_kaggle_train_test_disjoint(kaggle_env):
    b = SarData().load("mstar_kaggle", seed=0)
    tr = {x.tobytes() for x in b.X_train}
    assert not any(x.tobytes() in tr for x in b.X_test)


def test_kaggle_cache_matches_fresh_load(kaggle_env):
    a = SarData().load("mstar_kaggle", seed=0)
    assert (kaggle_env / "mstar_kaggle8" / ".argus_cache.npz").exists()
    b = SarData().load("mstar_kaggle", seed=0)
    assert np.array_equal(a.X_train, b.X_train) and np.array_equal(a.y_test, b.y_test)


def test_kaggle_missing_data_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="mstar_kaggle8"):
        SarData().load("mstar_kaggle", seed=0)


# ---- real source: SAMPLE (D13) and angle protocols (D12) ----
from fixtures_data import make_sample_tree
from radar.sar.real import SAMPLE_CLASSES, SAMPLE_FOE


@pytest.fixture
def sample_env(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_DATA", str(tmp_path))
    return make_sample_tree(tmp_path / "sample")


@pytest.mark.parametrize("split", ["standard", "sim2real", "aspect_holdout"])
def test_sample_split_protocols(sample_env, split):
    b = SarData().load("sample", seed=0, split=split)
    mt, ms = b.meta_train, b.meta_test
    if split == "standard":
        assert (mt["depression_deg"] == 17).all() and (ms["depression_deg"] < 17).all()
        assert (mt["synthetic"] == 0).all() and (ms["synthetic"] == 0).all()
    if split == "sim2real":
        assert (mt["synthetic"] == 1).all() and (ms["synthetic"] == 0).all()
    if split == "aspect_holdout":
        assert (mt["aspect_deg"] < 45).all() and (ms["aspect_deg"] >= 45).all() and (ms["synthetic"] == 0).all()
    assert b.class_names == SAMPLE_CLASSES and b.foe_classes == SAMPLE_FOE and b.X_test_clean is None
    assert b.X_train.shape[1:] == (64, 64) and b.X_train.dtype == np.float32 and b.X_train.max() <= 1
    assert all(len(v) == len(b.y_train) for v in mt.values()) and all(len(v) == len(b.y_test) for v in ms.values())


def test_synthetic_aspect_holdout_ranges():
    b = SarData().load("synthetic", seed=0, split="aspect_holdout")
    assert (b.meta_test["aspect_deg"] >= 180).all() and (b.meta_train["aspect_deg"] < 180).all()
    assert b.X_test_clean is not None and b.X_test_clean.shape == b.X_test.shape


def test_split_missing_class_raises(sample_env):
    for f in (sample_env / "png_images" / "qpm" / "real" / "m1").glob("*elevDeg_017*"):
        f.unlink()
    with pytest.raises(ValueError, match="M1"):
        SarData().load("sample", seed=0, split="standard")


def test_sample_missing_data_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="SAMPLE_dataset_public"):
        SarData().load("sample", seed=0)


def test_sample_skips_corrupt_file(sample_env):
    bad = sample_env / "png_images" / "qpm" / "real" / "m1" / "m1_real_A_elevDeg_017_azCenter_020_22_serial_99.png"
    bad.write_bytes(b"not a png")
    with pytest.warns(UserWarning, match="serial_99"):
        b = SarData().load("sample", seed=0)
    assert "Skipped 1" in b.source_note
