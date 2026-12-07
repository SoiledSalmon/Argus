"""python -m radar.core.run: train, evaluate and sweep every (data, source, split) over seeds; save models and results.

Layout (D16): results/<data>/<source>/<split>/{summary,robustness,breakdown}.csv + metrics.json (mean ± std over
seeds, committed) and seed<k>/ (per-seed tables; seed<k>/raw/ is gitignored). Models: models/<...>/<split>/seed<k>/.
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from importlib.metadata import version

import pandas as pd

from radar.core import paths
from radar.core.ablation import ablation as run_ablation
from radar.core.aggregate import mean_std
from radar.core.device import device
from radar.core.evaluate import metrics
from radar.core.ffdirect import FF_COLS, ff_direct
from radar.core.models import MODEL_NAMES, make_predictor, save_models, subsample, train_models
from radar.core.robustness import breakdown, pooled_breakdown, sweep
from radar.registry import DATA_TYPES

SUMMARY_COLS = ["model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "ff_accuracy",
                "ff_precision", "ff_recall", "ff_f1", "train_seconds", "infer_ms_per_sample"]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=paths._REPO).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _versions() -> dict:
    return {p: version(p) for p in ("torch", "scikit-learn", "xgboost", "numpy")}


def run_seed(data: str, source: str, split: str, seed: int, names: tuple[str, ...], quick: bool, out,
             ff: bool = False, abl: bool = False) -> dict:
    """One seed: train, evaluate, sweep; writes out/seed<k>/ and the seed's models. Returns what aggregation needs."""
    dt = DATA_TYPES[data]
    bundle = dt.load(source, seed, split)
    if quick:
        bundle = subsample(bundle, 20, 5, seed)
    fitted, secs = train_models(dt, bundle, names, seed, cnn_epochs=2 if quick else 30)
    predictors = {n: make_predictor(dt, n, fitted[n]) for n in names}

    rows, raw, preds = [], {}, {}
    for n in names:
        t = time.perf_counter()
        proba = predictors[n](bundle.X_test)
        infer_ms = (time.perf_counter() - t) / len(bundle.X_test) * 1000
        m = metrics(bundle.y_test, proba, bundle.class_names, bundle.foe_classes)
        preds[n] = proba.argmax(1)
        raw[n] = {k: m[k] for k in ("report", "cm", "ff_cm")}
        rows.append({**{k: m[k] for k in SUMMARY_COLS[1:9]}, "model": n,
                     "train_seconds": secs[n], "infer_ms_per_sample": infer_ms})
    rob = sweep(dt, bundle, predictors, seed)
    summary = pd.DataFrame(rows, columns=SUMMARY_COLS)

    sd = out / f"seed{seed}"
    (sd / "raw").mkdir(parents=True, exist_ok=True)
    summary.to_csv(sd / "summary.csv", index=False)
    rob.to_csv(sd / "robustness.csv", index=False)
    breakdown(bundle, preds).to_csv(sd / "breakdown.csv", index=False)
    (sd / "raw" / "metrics.json").write_text(json.dumps(raw, indent=1, default=float))
    md = paths.models_dir(data, source, split, seed)
    save_models(fitted, md)
    ff_df = None
    if ff:
        ff_fitted, direct = ff_direct(dt, bundle, names, seed, cnn_epochs=2 if quick else 30)
        derived = [{"model": r["model"], "mode": "derived", **{k: r[k] for k in FF_COLS}} for r in rows]
        ff_df = pd.DataFrame(derived + direct, columns=["model", "mode", *FF_COLS])
        ff_df.to_csv(sd / "ff_direct.csv", index=False)
        save_models(ff_fitted, md / "ff")
    abl_df = None
    if abl:
        abl_df = pd.DataFrame(run_ablation(dt, bundle, seed), columns=["feature_set", "model", "accuracy", "macro_f1"])
        abl_df.to_csv(sd / "ablation.csv", index=False)
    return {"bundle": bundle, "summary": summary, "rob": rob, "preds": preds, "raw": raw,
            "added_noise": rob.attrs["added_noise"], "ff": ff_df, "ablation": abl_df}


def run_one(data: str, source: str, split: str, seeds: list[int], models: tuple[str, ...], quick: bool,
            ff_direct: bool = True, ablation: bool = True) -> None:
    """All seeds of one (data, source, split), then mean ± std. Raises FileNotFoundError before writing anything
    if the source's data is missing."""
    dt = DATA_TYPES[data]
    dt.load(source, seeds[0], split)  # fail fast (missing data, bad split) before clearing old results
    start = time.perf_counter()
    names = tuple(n for n in MODEL_NAMES if n in models)
    out = paths.results_dir(data, source, split)
    shutil.rmtree(out, ignore_errors=True)  # no stale seeds from an earlier run with more seeds
    shutil.rmtree(paths.models_dir(data, source, split, seeds[0]).parent, ignore_errors=True)
    standard = split == "standard"  # ff-direct and ablations answer model questions, so once per source
    runs = [run_seed(data, source, split, s, names, quick, out, ff=ff_direct and standard,
                     abl=ablation and standard) for s in seeds]

    summary = mean_std([r["summary"] for r in runs], ["model"])
    summary.to_csv(out / "summary.csv", index=False)
    mean_std([r["rob"] for r in runs], ["model", "level"]).to_csv(out / "robustness.csv", index=False)
    pooled_breakdown([(r["bundle"], r["preds"]) for r in runs]).to_csv(out / "breakdown.csv", index=False)
    if runs[0]["ff"] is not None:
        mean_std([r["ff"] for r in runs], ["model", "mode"]).to_csv(out / "ff_direct.csv", index=False)
    if runs[0]["ablation"] is not None:
        mean_std([r["ablation"] for r in runs], ["feature_set", "model"]).to_csv(out / "ablation.csv", index=False)
    b0 = runs[0]["bundle"]
    info = {"data": data, "source": source, "split": split, "seeds": list(seeds), "quick": quick,
            "class_names": b0.class_names, "foe_classes": sorted(b0.foe_classes),
            "perturbation": dt.perturbation, "added_noise": runs[0]["added_noise"],
            "source_note": b0.source_note, "foe_note": dt.foe_note[source],
            "n_train": len(b0.y_train), "n_test": len(b0.y_test),
            "device": str(device()), "git_commit": _git_commit(), "versions": _versions(),
            "wall_seconds": time.perf_counter() - start,
            **{k: {n: runs[0]["raw"][n][k] for n in names} for k in ("cm", "ff_cm", "report")}}
    (out / "metrics.json").write_text(json.dumps(info, indent=1, default=float))
    print(f"\n== {data} / {source} / {split} (seeds {list(seeds)}{', quick' if quick else ''}) ==")
    cols = ["model", "accuracy", "accuracy_std", "macro_f1", "ff_accuracy"]
    print(summary[cols].round(3).to_string(index=False))


def combos(data: str, source: str, split: str) -> list[tuple[str, str, str]]:
    """Expand 'all' over the data types' declared sources and splits; unknown names raise ValueError."""
    out = []
    for d in (DATA_TYPES if data == "all" else [data]):
        dt = DATA_TYPES[d]
        srcs = list(dt.splits) if source == "all" else [source]
        for s in srcs:
            if s not in dt.splits:
                if source == "all":
                    continue
                raise ValueError(f"{d} has no source {s!r}; known: {list(dt.splits)}")
            sps = dt.splits[s] if split == "all" else [split]
            for sp in sps:
                if sp not in dt.splits[s]:
                    raise ValueError(f"{d}/{s} has no split {sp!r}; known: {dt.splits[s]}")
                out.append((d, s, sp))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m radar.core.run")
    ap.add_argument("--data", choices=[*DATA_TYPES, "all"], default="all")
    ap.add_argument("--source", default="synthetic", help="a source name, or 'all'")
    ap.add_argument("--split", default="standard", help="a protocol name, or 'all'")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    ap.add_argument("--quick", action="store_true", help="tiny subsample + 2 CNN epochs, for smoke tests")
    ap.add_argument("--no-ff-direct", action="store_true", help="skip the direct Friend/Foe classifiers")
    ap.add_argument("--no-ablation", action="store_true", help="skip the feature-group ablations")
    ap.add_argument("--final", action="store_true",
                    help="reproduce every reported number: all data, sources and splits, seeds 0 1 2, then the report")
    a = ap.parse_args(argv)
    if a.final:
        if a.quick:
            ap.error("--final and --quick are exclusive")
        a.data, a.source, a.split, a.seeds = "all", "all", "all", [0, 1, 2]
    try:
        todo = combos(a.data, a.source, a.split)
    except ValueError as e:
        ap.error(str(e))
    if a.quick and "RADAR_ROOT" not in os.environ:  # smoke runs must never overwrite the real results/models
        os.environ["RADAR_ROOT"] = tempfile.mkdtemp(prefix="radar-quick-")
        print(f"--quick: writing to {os.environ['RADAR_ROOT']}")
    ran = 0
    for d, s, sp in todo:
        try:
            run_one(d, s, sp, a.seeds, tuple(a.models), a.quick, not a.no_ff_direct, not a.no_ablation)
            ran += 1
        except FileNotFoundError as e:
            print(f"SKIP {d}/{s}/{sp}: {e}")
    if not ran:
        raise SystemExit("nothing ran: every requested source is missing its data (see SKIP lines above)")
    if a.final:
        from radar.core import report
        report.main([])


if __name__ == "__main__":
    main()
