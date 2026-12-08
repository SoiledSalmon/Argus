import matplotlib; matplotlib.use("Agg")
import pandas as pd

from radar.core import figures


def test_report_from_quick_root(quick_root, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(quick_root))
    monkeypatch.setenv("RADAR_DATA", str(quick_root / "data"))
    from radar.core import report
    report.main([])
    rep = (quick_root / "results" / "REPORT.md").read_text(encoding="utf-8")
    assert "±" in rep and "Limitations" in rep and "arbitrary" in rep.lower() and "--final" in rep
    assert "sar / sample" in rep and "sim2real" in rep and "Protocol comparison" in rep
    figs = list((quick_root / "results" / "figures").glob("*.png"))
    for kind in ("robustness", "confusion", "protocols", "samples", "ff_direct", "ablation", "breakdown"):
        assert any(kind in f.name for f in figs), kind
    assert all(f.with_suffix(".pdf").exists() for f in figs)


def test_report_without_data_skips_sample_grids(quick_root, tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(quick_root))
    monkeypatch.setenv("RADAR_DATA", str(tmp_path / "none"))
    from radar.core import report
    report.main([])
    rep = (quick_root / "results" / "REPORT.md").read_text(encoding="utf-8")
    assert "sample grid skipped" in rep


def test_metric_bars_handles_missing_std_column():
    s = pd.DataFrame({"model": ["cnn", "svm"], "accuracy": [0.9, 0.7]})
    fig = figures.metric_bars(s, "accuracy")
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["SVM", "CNN"]


def test_protocol_gaps_states_best_model_drop_per_protocol():
    from radar.core.report import protocol_gaps
    std = pd.DataFrame({"model": ["rf", "cnn"], "accuracy": [0.80, 0.95]})
    hold = pd.DataFrame({"model": ["rf", "cnn"], "accuracy": [0.50, 0.40]})
    lines = protocol_gaps({"standard": std, "aspect_holdout": hold})
    assert lines == ["`aspect_holdout`: best model rf at 0.500, vs cnn at 0.950 on `standard` (-45.0 points)."]
    assert protocol_gaps({"standard": std}) == []
