import matplotlib; matplotlib.use("Agg")
import numpy as np, pytest, torch
from matplotlib.figure import Figure
from radar.contracts import DataBundle, DataType
from radar.registry import DATA_TYPES


@pytest.fixture(scope="module", params=sorted(DATA_TYPES))
def dtb(request):
    dt = DATA_TYPES[request.param]
    return dt, dt.load("synthetic", seed=0)


def test_types_and_attributes(dtb):
    dt, b = dtb
    assert isinstance(dt, DataType) and isinstance(b, DataBundle)
    assert DATA_TYPES[dt.name] is dt
    assert dt.perturbation and len(dt.levels) >= 2


def test_bundle_shapes(dtb):
    dt, b = dtb
    n = len(b.class_names)
    assert len(b.X_train) == len(b.y_train) > 0 and len(b.X_test) == len(b.y_test) > 0
    assert b.y_train.dtype == np.int64 and b.y_test.dtype == np.int64
    assert set(np.unique(b.y_train)) == set(range(n)) == set(np.unique(b.y_test))
    assert set(b.foe_classes) <= set(b.class_names) and 0 < len(b.foe_classes) < n
    if b.X_test_clean is not None:
        assert b.X_test_clean.shape == b.X_test.shape
    for v in b.meta_test.values():
        assert v.shape == (len(b.y_test),)


def test_same_seed_same_bundle(dtb):
    dt, b = dtb
    assert np.array_equal(dt.load("synthetic", seed=0).X_test, b.X_test)


def test_features(dtb):
    dt, b = dtb
    F = dt.features(b.X_test[:8])
    assert F.ndim == 2 and F.shape[0] == 8 and F.dtype == np.float32 and np.isfinite(F).all()


def test_cnn_path(dtb):
    dt, b = dtb
    Xc = dt.to_cnn_input(b.X_test[:4])
    assert Xc.ndim == 4 and Xc.dtype == np.float32
    out = dt.build_cnn(len(b.class_names))(torch.from_numpy(Xc))
    assert tuple(out.shape) == (4, len(b.class_names))


def test_perturb_deterministic(dtb):
    dt, b = dtb
    src = (b.X_test_clean if b.X_test_clean is not None else b.X_test)[:4]
    a, a2 = dt.perturb(src, dt.levels[0], seed=1), dt.perturb(src, dt.levels[0], seed=1)
    assert a.shape == src.shape and a.dtype == src.dtype and np.array_equal(a, a2)


def test_render(dtb):
    dt, b = dtb
    assert isinstance(dt.render(b.X_test[0]), Figure)


def test_contract_v2_attributes(dtb):
    dt, b = dtb
    for src, sp in dt.splits.items():
        assert sp[0] == "standard" and src in dt.foe_note and "arbitrary" in dt.foe_note[src].lower()
    assert isinstance(b.source_note, str) and b.source_note
    assert isinstance(b.meta_train, dict) and isinstance(dt.feature_groups, dict)


def test_unknown_split_raises(dtb):
    dt, _ = dtb
    with pytest.raises(ValueError):
        dt.load("synthetic", seed=0, split="bogus")


def test_data_dir_env(monkeypatch, tmp_path):
    from radar.datadir import data_dir
    monkeypatch.setenv("RADAR_DATA", str(tmp_path))
    assert data_dir() == tmp_path


def test_unknown_source_raises(dtb):
    dt, _ = dtb
    with pytest.raises(ValueError):
        dt.load("bogus", seed=0)


# ---- platform: paths and metrics ----
from radar.core import evaluate, paths


def test_friend_foe_mapping():
    assert evaluate.friend_foe(np.array([0, 1, 2]), ["a", "b", "c"], frozenset({"b"})).tolist() == [False, True, False]


def test_metrics_values():
    proba = np.eye(3)[[0, 1, 1, 2]]              # predicts a, b, b, c
    m = evaluate.metrics(np.array([0, 1, 2, 2]), proba, ["a", "b", "c"], frozenset({"b"}))
    assert m["accuracy"] == 0.75 and m["ff_accuracy"] == 0.75
    assert m["ff_recall"] == 1.0 and m["ff_precision"] == 0.5
    assert m["cm"][2] == [0, 1, 1] and m["ff_cm"] == [[2, 1], [0, 1]]


def test_paths_follow_env(monkeypatch, tmp_path):
    monkeypatch.setenv("RADAR_ROOT", str(tmp_path))
    assert paths.results_dir("sar", "synthetic", "standard") == tmp_path / "results" / "sar" / "synthetic" / "standard"
    assert paths.models_dir("sar", "sample", "sim2real", 2) == tmp_path / "models" / "sar" / "sample" / "sim2real" / "seed2"
    assert "python -m radar.core.run --data sar --source sample --split sim2real" in paths.run_hint("sar", "sample", "sim2real")


# ---- platform: classical models and CNN loop ----
from radar.core.classical import build_classical
from radar.core.deep import train_cnn, cnn_proba


def _toy(n=120, seed=0):
    r = np.random.default_rng(seed); y = np.arange(n) % 3
    return (r.normal(size=(n, 5)) + y[:, None] * 3).astype(np.float32), y.astype(np.int64)


def test_classical_fit_proba_deterministic():
    X, y = _toy()
    for name, m in build_classical(0).items():
        p = m.fit(X, y).predict_proba(X[:1])
        assert p.shape == (1, 3) and np.isclose(p.sum(), 1)
        assert np.allclose(p, build_classical(0)[name].fit(X, y).predict_proba(X[:1]))


def test_cnn_learns_toy_images_deterministically():
    y = (np.arange(80) % 2).astype(np.int64)
    X = (np.random.default_rng(0).normal(size=(80, 1, 8, 8)) * 0.1 + y[:, None, None, None]).astype(np.float32)
    def net():
        torch.manual_seed(0)
        return torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 2))
    p = cnn_proba(train_cnn(net(), X, y, seed=0, max_epochs=20, lr=1e-2), X)
    assert (p.argmax(1) == y).mean() > 0.9 and np.allclose(p.sum(1), 1, atol=1e-5)
    assert np.allclose(p, cnn_proba(train_cnn(net(), X, y, seed=0, max_epochs=20, lr=1e-2), X), atol=1e-5)


# ---- platform: train / save / load / predict ----
from radar.core.models import train_models, make_predictor, save_models, load_models, subsample


def test_train_save_load_roundtrip(tmp_path):
    dt = DATA_TYPES["sar"]; b = subsample(dt.load("synthetic", 0), 6, 2, seed=0)
    models, secs = train_models(dt, b, ("svm", "cnn"), seed=0, cnn_epochs=1)
    save_models(models, tmp_path)
    loaded = load_models(dt, len(b.class_names), tmp_path)
    assert list(loaded) == ["svm", "cnn"] and set(secs) == {"svm", "cnn"}
    for n in loaded:
        a, c = make_predictor(dt, n, models[n])(b.X_test[:1]), make_predictor(dt, n, loaded[n])(b.X_test[:1])
        assert a.shape == (1, len(b.class_names)) and np.isclose(a.sum(), 1) and np.allclose(a, c, atol=1e-5)


# ---- platform: robustness ----
from dataclasses import replace
from radar.core.robustness import sweep, breakdown


def test_sweep_and_breakdown_shapes():
    dt = DATA_TYPES["sar"]; b = subsample(dt.load("synthetic", 0), 4, 2, seed=0)
    n = len(b.class_names); oracle = lambda X: np.full((len(X), n), 1 / n)
    df = sweep(dt, b, {"u": oracle}, seed=0)
    assert list(df.columns) == ["model", "level", "accuracy", "ff_accuracy"] and len(df) == len(dt.levels)
    assert df.attrs["added_noise"] is False
    assert sweep(dt, replace(b, X_test_clean=None), {"u": oracle}, seed=0).attrs["added_noise"] is True
    meta = {"const": np.full(len(b.y_test), 15.0), "angle": np.linspace(0, 359, len(b.y_test))}
    bd = breakdown(replace(b, meta_test=meta), {"u": b.y_test.copy()})
    assert (bd[bd.key == "const"].shape[0] == 1) and (bd.accuracy == 1.0).all()
    assert bd[bd.key == "angle"].n.sum() == len(b.y_test)


# ---- platform: run command ----
import json
import pandas as pd
from radar.core import run


def test_quick_run_writes_everything(quick_root):
    for d in DATA_TYPES:
        r = quick_root / "results" / d / "synthetic" / "standard"
        s = pd.read_csv(r / "summary.csv")
        assert s.model.tolist() == ["svm", "rf", "xgb", "cnn"] and s.accuracy.between(0, 1).all()
        assert "accuracy_std" in s and (s.accuracy_std >= 0).all()
        rob = pd.read_csv(r / "robustness.csv")
        assert len(rob) == 4 * len(DATA_TYPES[d].levels) and "accuracy_std" in rob
        assert (r / "breakdown.csv").exists() and (r / "seed0" / "raw" / "metrics.json").exists()
        assert (r / "seed0" / "summary.csv").exists() and (r / "seed1" / "summary.csv").exists()
        info = json.loads((r / "metrics.json").read_text())
        assert info["seeds"] == [0, 1] and set(info["cm"]) == {"svm", "rf", "xgb", "cnn"}
        assert info["class_names"] and info["source_note"] and "arbitrary" in info["foe_note"].lower()
        assert info["device"] and info["git_commit"] and "torch" in info["versions"]
        assert (quick_root / "models" / d / "synthetic" / "standard" / "seed0" / "cnn.pt").exists()
        assert (quick_root / "models" / d / "synthetic" / "standard" / "seed1" / "cnn.pt").exists()


def test_rerun_with_fewer_seeds_leaves_no_stale_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(tmp_path))
    run.main(["--data", "sar", "--models", "svm", "--seeds", "0", "1", "--quick"])
    run.main(["--data", "sar", "--models", "svm", "--seeds", "0", "--quick"])
    r = tmp_path / "results" / "sar" / "synthetic" / "standard"
    assert not (r / "seed1").exists() and not (tmp_path / "models" / "sar" / "synthetic" / "standard" / "seed1").exists()


def test_missing_data_is_skipped_not_fatal(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RADAR_ROOT", str(tmp_path)); monkeypatch.setenv("RADAR_DATA", str(tmp_path / "nodata"))
    run.main(["--data", "sar", "--source", "all", "--models", "svm", "--quick"])  # synthetic runs; real sources skip
    assert (tmp_path / "results" / "sar" / "synthetic" / "standard" / "metrics.json").exists()
    assert "SKIP sar/mstar_kaggle/standard" in capsys.readouterr().out


def test_nothing_ran_exits_nonzero(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(tmp_path)); monkeypatch.setenv("RADAR_DATA", str(tmp_path / "nodata"))
    with pytest.raises(SystemExit, match="nothing ran"):
        run.main(["--data", "sar", "--source", "mstar_kaggle", "--quick"])


def test_quick_run_covers_real_sources(quick_root):
    info = json.loads((quick_root / "results" / "sar" / "mstar_kaggle" / "standard" / "metrics.json").read_text())
    assert info["class_names"][0] == "2S1" and info["added_noise"] is True


def test_unknown_split_on_cli_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(tmp_path))
    with pytest.raises(SystemExit):
        run.main(["--data", "sar", "--split", "bogus", "--quick"])


def test_model_subset_writes_only_those(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(tmp_path))
    run.main(["--data", "sar", "--models", "svm", "cnn", "--quick"])
    assert pd.read_csv(tmp_path / "results" / "sar" / "synthetic" / "standard" / "summary.csv").model.tolist() == ["svm", "cnn"]


# ---- app: every page renders after a run, and shows the run command when nothing is saved ----
import shutil
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
PAGES = [APP / "app.py", *sorted((APP / "pages").glob("*.py"))]


def test_app_has_three_pages():
    assert [p.name for p in PAGES[1:]] == ["1_Predict.py", "2_Compare_Models.py", "3_Robustness.py"]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_pages_render_after_run(page, quick_root, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(quick_root))
    at = AppTest.from_file(str(page), default_timeout=120).run()
    assert not at.exception


def test_pick_ignores_dirs_without_metrics(quick_root, tmp_path, monkeypatch):
    root = tmp_path / "root"; shutil.copytree(quick_root, root)
    (root / "results" / "sar" / "stale").mkdir()              # old-layout folder: no metrics.json anywhere
    (root / "results" / "sar" / "stale" / "summary.csv").write_text("model,accuracy\nsvm,0.5\n")
    monkeypatch.setenv("RADAR_ROOT", str(root))
    at = AppTest.from_file(str(APP / "pages" / "2_Compare_Models.py"), default_timeout=120).run()
    assert not at.exception and "stale" not in at.sidebar.selectbox(key="source_sar").options


@pytest.mark.parametrize("page", PAGES[1:], ids=lambda p: p.name)
def test_pages_show_run_hint_when_empty(page, tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(tmp_path))
    at = AppTest.from_file(str(page), default_timeout=120).run()
    assert not at.exception and any("radar.core.run" in e.value for e in at.error)


def test_predict_generate_mode_on_signal(quick_root, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(quick_root))
    at = AppTest.from_file(str(APP / "pages" / "1_Predict.py"), default_timeout=120).run()
    at.sidebar.selectbox(key="data").set_value("signal").run()
    at.radio[0].set_value("Generate class C at level L").run()
    at.select_slider[0].set_value(20).run()
    assert not at.exception and len(at.dataframe) == 1 and len(at.dataframe[0].value) == 4


# ---- audit fixes ----
import os
import shutil


def test_quick_run_never_touches_repo_results(monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", "placeholder")
    monkeypatch.delenv("RADAR_ROOT")  # unset now; monkeypatch removes whatever main() sets at teardown
    repo = Path(__file__).resolve().parents[1]
    before = {p: p.stat().st_mtime for p in (repo / "results").rglob("*.csv")}
    run.main(["--data", "sar", "--models", "svm", "--quick"])
    assert os.environ["RADAR_ROOT"] != str(repo) and (Path(os.environ["RADAR_ROOT"]) / "results" / "sar").exists()
    assert before == {p: p.stat().st_mtime for p in (repo / "results").rglob("*.csv")}


def test_saving_replaces_models_from_an_older_run(tmp_path):
    dt = DATA_TYPES["sar"]; b = subsample(dt.load("synthetic", 0), 6, 2, seed=0)
    save_models(train_models(dt, b, ("svm", "cnn"), seed=0, cnn_epochs=1)[0], tmp_path)
    save_models(train_models(dt, b, ("svm",), seed=0)[0], tmp_path)
    assert list(load_models(dt, len(b.class_names), tmp_path)) == ["svm"]


def test_predict_shows_run_hint_for_mismatched_model(quick_root, tmp_path, monkeypatch):
    root = tmp_path / "root"
    shutil.copytree(quick_root, root)
    from sklearn.linear_model import LogisticRegression
    import joblib
    stale = LogisticRegression().fit(np.random.default_rng(0).normal(size=(20, 3)), np.arange(20) % 10)  # trained on 3 features: an older code version
    joblib.dump(stale, root / "models" / "sar" / "synthetic" / "standard" / "seed0" / "svm.joblib")
    monkeypatch.setenv("RADAR_ROOT", str(root))
    at = AppTest.from_file(str(APP / "pages" / "1_Predict.py"), default_timeout=120).run()
    assert not at.exception and any("radar.core.run" in e.value for e in at.error)


def test_app_picks_up_models_from_a_new_run(quick_root, tmp_path, monkeypatch):
    root = tmp_path / "root"
    shutil.copytree(quick_root, root)
    monkeypatch.setenv("RADAR_ROOT", str(root))
    page = str(APP / "pages" / "1_Predict.py")
    assert len(AppTest.from_file(page, default_timeout=120).run().dataframe[0].value) == 4
    (root / "models" / "sar" / "synthetic" / "standard" / "seed0" / "svm.joblib").unlink()  # what a `--models rf xgb cnn` re-run leaves
    assert len(AppTest.from_file(page, default_timeout=120).run().dataframe[0].value) == 3


def test_classical_models_use_no_deprecated_options():
    import warnings
    X, y = _toy()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for m in build_classical(0).values():
            m.fit(X, y).predict_proba(X[:2])


# ---- device policy (D15) ----
def test_device_env_override(monkeypatch):
    from radar.core.device import device
    monkeypatch.setenv("RADAR_DEVICE", "cpu")
    assert device().type == "cpu"


def test_train_cnn_returns_cpu_eval_model():
    y = (np.arange(40) % 2).astype(np.int64)
    X = (np.random.default_rng(0).normal(size=(40, 1, 8, 8)) + y[:, None, None, None]).astype(np.float32)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(2, 2))
    m = train_cnn(net, X, y, seed=0, max_epochs=2)
    assert all(p.device.type == "cpu" for p in m.parameters()) and not m.training


def test_svm_trains_when_a_class_has_fewer_than_5_samples():
    X, y = _toy(9)                                  # 3 samples per class: default 5-fold calibration cannot split
    from radar.core.classical import fit_classical
    m = fit_classical(build_classical(0)["svm"], X, y)
    assert m.predict_proba(X[:2]).shape == (2, 3)


def test_svm_with_a_singleton_class_raises_clearly():
    from radar.core.classical import fit_classical
    X, y = _toy(9); y[0] = 3                        # class 3 has a single sample
    with pytest.raises(ValueError, match="at least 2"):
        fit_classical(build_classical(0)["svm"], X, y)


# ---- direct Friend/Foe classifiers (spec 5.6) ----
def test_ff_direct_rows_and_models(quick_root):
    r = quick_root / "results" / "sar" / "synthetic" / "standard"
    f = pd.read_csv(r / "ff_direct.csv")
    assert set(f["mode"]) == {"derived", "direct"} and set(f.model) == {"svm", "rf", "xgb", "cnn"}
    assert f.ff_accuracy.between(0, 1).all() and "ff_accuracy_std" in f and len(f) == 8
    from radar.core.models import load_ff_models
    ms = load_ff_models(DATA_TYPES["sar"], quick_root / "models" / "sar" / "synthetic" / "standard" / "seed0")
    assert set(ms) == {"svm", "rf", "xgb", "cnn"}
    assert not (quick_root / "results" / "sar" / "synthetic" / "aspect_holdout" / "ff_direct.csv").exists()


def test_ff_direct_predicts_two_classes():
    from radar.core.ffdirect import ff_direct
    dt = DATA_TYPES["signal"]; b = subsample(dt.load("synthetic", 0), 6, 3, seed=0)
    fitted, rows = ff_direct(dt, b, ("rf", "cnn"), seed=0, cnn_epochs=1)
    assert [r["model"] for r in rows] == ["rf", "cnn"] and all(r["mode"] == "direct" for r in rows)
    assert make_predictor(dt, "cnn", fitted["cnn"])(b.X_test[:3]).shape == (3, 2)


# ---- feature-group ablations (spec 5.7) ----
def test_feature_groups_tile_features(dtb):
    dt, b = dtb
    F = dt.features(b.X_test[:2]); cols = np.zeros(F.shape[1], int)
    for s in dt.feature_groups.values():
        cols[s] += 1
    assert len(dt.feature_groups) == 3 and (cols == 1).all()


def test_ablation_rows():
    from radar.core.ablation import ablation
    dt = DATA_TYPES["signal"]; b = subsample(dt.load("synthetic", 0), 6, 3, seed=0)
    rows = pd.DataFrame(ablation(dt, b, seed=0))
    assert set(rows.feature_set) == {"all", *(f"{k}:{g}" for g in dt.feature_groups for k in ("only", "minus"))}
    assert set(rows.model) == {"svm", "rf", "xgb"} and rows.accuracy.between(0, 1).all() and len(rows) == 7 * 3


def test_ablation_written(quick_root):
    a = pd.read_csv(quick_root / "results" / "signal" / "synthetic" / "standard" / "ablation.csv")
    assert {"all", "only:if_track", "minus:phase_hist"} <= set(a.feature_set) and "accuracy_std" in a
    assert not (quick_root / "results" / "signal" / "synthetic" / "snr_holdout" / "ablation.csv").exists()


def test_xgb_follows_device_policy_and_is_saved_for_cpu(monkeypatch):
    from radar.core.classical import fit_classical
    from radar.core.device import device
    X, y = _toy()
    m = build_classical(0)["xgb"]
    assert m.get_params()["device"] == device().type and m.get_params()["max_bin"] == 64
    fit_classical(m, X, y)
    assert m.get_params()["device"] == "cpu"            # predictions and saved models never need a GPU
    monkeypatch.setenv("RADAR_DEVICE", "cpu")
    assert build_classical(0)["xgb"].get_params()["device"] == "cpu"


# ---- --final preset (spec 5.2) ----
def test_final_expands_to_full_matrix_then_report(monkeypatch):
    calls, reported = [], []
    monkeypatch.setattr(run, "run_one", lambda *a, **k: calls.append(a))
    monkeypatch.setattr("radar.core.report.main", lambda argv=None: reported.append(True))
    run.main(["--final"])
    combos = {a[:3] for a in calls}
    assert ("sar", "sample", "sim2real") in combos and ("signal", "synthetic", "snr_holdout") in combos
    assert len(combos) == sum(len(sp) for dt in DATA_TYPES.values() for sp in dt.splits.values())
    assert all(list(a[3]) == [0, 1, 2] for a in calls) and reported == [True]


def test_final_and_quick_are_exclusive():
    with pytest.raises(SystemExit):
        run.main(["--final", "--quick"])


# ---- app exposes every result (spec 5.9) ----
COMBOS = [("sar", "sample", "sim2real"), ("sar", "mstar_kaggle", "standard"), ("signal", "synthetic", "snr_holdout"),
          ("sar", "synthetic", "standard")]


@pytest.mark.parametrize("combo", COMBOS, ids=lambda c: "-".join(c))
@pytest.mark.parametrize("page", PAGES[1:], ids=lambda p: p.name)
def test_pages_render_every_source_split(page, combo, quick_root, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(quick_root)); monkeypatch.setenv("RADAR_DATA", str(quick_root / "data"))
    d, s, sp = combo
    at = AppTest.from_file(str(page), default_timeout=180).run()
    at.sidebar.selectbox(key="data").set_value(d).run()
    at.sidebar.selectbox(key=f"source_{d}").set_value(s).run()
    at.sidebar.selectbox(key=f"split_{d}_{s}").set_value(sp).run()
    assert not at.exception and not at.error


def test_home_shows_a_card_per_source(quick_root, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(quick_root)); monkeypatch.setenv("RADAR_DATA", str(quick_root / "data"))
    at = AppTest.from_file(str(APP / "app.py"), default_timeout=180).run()
    text = " ".join(m.value for m in [*at.markdown, *at.subheader])
    assert not at.exception and "MSTAR (Kaggle" in text and "sim2real" in text and "arbitrary" in text.lower()


def test_pages_render_without_data(quick_root, tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(quick_root)); monkeypatch.setenv("RADAR_DATA", str(tmp_path / "none"))
    import streamlit as st
    st.cache_resource.clear()                   # a fresh app process: no bundle cached from earlier tests
    for page in [APP / "app.py", *PAGES[2:]]:   # Home, Compare, Robustness render from committed files
        assert not AppTest.from_file(str(page), default_timeout=180).run().exception
    at = AppTest.from_file(str(APP / "pages" / "1_Predict.py"), default_timeout=180).run()
    at.sidebar.selectbox(key="source_sar").set_value("sample").run()
    assert not at.exception and any("data" in e.value.lower() for e in [*at.error, *at.warning])


def test_predict_shows_direct_ff_column(quick_root, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(quick_root)); monkeypatch.setenv("RADAR_DATA", str(quick_root / "data"))
    at = AppTest.from_file(str(APP / "pages" / "1_Predict.py"), default_timeout=180).run()
    df = at.dataframe[0].value
    assert "direct friend/foe" in df.columns and set(df["direct friend/foe"]) <= {"Friend", "Foe"}


def test_svm_calibration_is_not_inverted_on_class_ordered_grouped_labels():
    # Friend/Foe-style labels: each binary class is a union of object classes (10 clusters on a circle, labels
    # alternating), and rows come ordered by object class, as every loader returns them. Unshuffled calibration
    # folds then hold out whole clusters whose neighbours carry the other label, and the sigmoid flips
    # (accuracy 0.0025 before the fix; the raw SVC scores 0.9975).
    from radar.core.classical import build_classical, fit_classical
    rng = np.random.default_rng(0)
    F = np.concatenate([[np.cos(t) * 4, np.sin(t) * 4] + rng.normal(0, 0.3, (40, 2)) for t in np.arange(10) * np.pi / 5])
    y = np.repeat([0, 1] * 5, 40)
    m = build_classical(0)["svm"]
    fit_classical(m, F, y)
    assert (m.predict(F) == y).mean() > 0.95


def test_run_hint_names_missing_models_separately():
    # A clean clone has committed results but no models (gitignored): Predict must not claim "no results".
    hint = paths.run_hint("sar", "synthetic", "standard", what="models")
    assert "No saved models" in hint and "python -m radar.core.run --data sar --source synthetic" in hint
