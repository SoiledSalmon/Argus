"""Paper figures from result tables (spec 5.8). Each returns a matplotlib Figure (never pyplot state), so the report
writes them to PNG/PDF and the app shows the very same charts."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

MODEL_ORDER = ["svm", "rf", "xgb", "cnn"]
MODEL_LABEL = {"svm": "SVM", "rf": "Random Forest", "xgb": "XGBoost", "cnn": "CNN"}
PALETTE = {"svm": "#4C72B0", "rf": "#55A868", "xgb": "#C44E52", "cnn": "#8172B2"}
SERIES = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"]


def _models(df: pd.DataFrame) -> list[str]:
    return [m for m in MODEL_ORDER if m in set(df.model)]


def _style(ax, title: str = "", ylabel: str = "") -> None:
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def metric_bars(summary: pd.DataFrame, metric: str) -> Figure:
    """One bar per model, with ±std error bars when the column exists."""
    ms = _models(summary)
    s = summary.set_index("model").loc[ms]
    fig = Figure(figsize=(6, 3.6))
    ax = fig.add_subplot()
    err = s[f"{metric}_std"] if f"{metric}_std" in s else None
    ax.bar([MODEL_LABEL[m] for m in ms], s[metric], yerr=err, capsize=4, color=[PALETTE[m] for m in ms])
    for i, v in enumerate(s[metric]):
        ax.annotate(f"{v:.3f}", (i, v), ha="center", va="bottom", fontsize=8, xytext=(0, 6), textcoords="offset points")
    if metric not in ("train_seconds", "infer_ms_per_sample"):
        ax.set_ylim(0, 1.08)
    _style(ax, metric.replace("_", " "), metric)
    fig.tight_layout()
    return fig


def confusion(cm, labels: list[str], title: str) -> Figure:
    cm = np.asarray(cm)
    k = len(labels)
    fig = Figure(figsize=(max(3.2, 0.55 * k + 1.6), max(3.0, 0.5 * k + 1.4)))
    ax = fig.add_subplot()
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(k), yticks=range(k), xlabel="predicted", ylabel="true")
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, int(v), ha="center", va="center", fontsize=7, color="white" if norm[r, c] > 0.6 else "black")
    ax.set_title(title, fontsize=11, loc="left")
    fig.tight_layout()
    return fig


def robustness_curves(rob: pd.DataFrame, metric: str, x_label: str) -> Figure:
    """One line per model over the perturbation levels, with a ±std band."""
    fig = Figure(figsize=(6.4, 3.8))
    ax = fig.add_subplot()
    for m in _models(rob):
        d = rob[rob.model == m].sort_values("level")
        ax.plot(d.level, d[metric], marker="o", ms=4, color=PALETTE[m], label=MODEL_LABEL[m])
        if f"{metric}_std" in d:
            ax.fill_between(d.level, d[metric] - d[f"{metric}_std"], d[metric] + d[f"{metric}_std"],
                            color=PALETTE[m], alpha=0.15, lw=0)
    ax.set_xlabel(x_label)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, f"{metric.replace('_', ' ')} vs {x_label}", metric)
    fig.tight_layout()
    return fig


def _grouped(ax, groups: list[str], series: list[str], value, error=None, colors=None, labels=None) -> None:
    w = 0.8 / max(len(series), 1)
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        v = [value(g, s) for g in groups]
        e = [error(g, s) for g in groups] if error else None
        ax.bar(x + (i - (len(series) - 1) / 2) * w, v, w, yerr=e, capsize=3,
               color=(colors or SERIES)[i % len((colors or SERIES))], label=(labels or series)[i])
    ax.set_xticks(x, groups)


def breakdown_bars(bd: pd.DataFrame, key: str) -> Figure:
    d = bd[bd.key == key].copy()
    d["bin"] = [f"{lo:g}" if lo == hi else f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(d.bin_lo, d.bin_hi)]
    bins = list(dict.fromkeys(d["bin"]))
    ms = _models(d)
    acc = d.set_index(["bin", "model"]).accuracy
    fig = Figure(figsize=(max(6, 0.8 * len(bins) + 2), 3.6))
    ax = fig.add_subplot()
    _grouped(ax, bins, ms, lambda g, s: acc.get((g, s), np.nan), colors=[PALETTE[m] for m in ms],
             labels=[MODEL_LABEL[m] for m in ms])
    ax.set_xlabel(key)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, ncol=4)
    _style(ax, f"Accuracy by {key} (unperturbed test set)", "accuracy")
    fig.tight_layout()
    return fig


def protocol_compare(summaries: dict[str, pd.DataFrame], metric: str = "accuracy") -> Figure:
    """Grouped bars: models on the x axis, one bar per protocol (split) of the same source."""
    splits = list(summaries)
    ms = [m for m in MODEL_ORDER if any(m in set(s.model) for s in summaries.values())]
    idx = {sp: s.set_index("model") for sp, s in summaries.items()}

    def get(m, sp, col):
        return idx[sp][col].get(m, np.nan) if col in idx[sp] else 0.0

    fig = Figure(figsize=(6.8, 3.8))
    ax = fig.add_subplot()
    _grouped(ax, [MODEL_LABEL[m] for m in ms], splits,
             lambda g, sp: get(ms[[MODEL_LABEL[m] for m in ms].index(g)], sp, metric),
             lambda g, sp: get(ms[[MODEL_LABEL[m] for m in ms].index(g)], sp, f"{metric}_std"))
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, fontsize=8, title="protocol", title_fontsize=8)
    _style(ax, f"{metric.replace('_', ' ')} by protocol", metric)
    fig.tight_layout()
    return fig


def ff_compare(ff: pd.DataFrame, metric: str = "ff_accuracy") -> Figure:
    ms = _models(ff)
    v = ff.set_index(["model", "mode"])
    fig = Figure(figsize=(6.4, 3.6))
    ax = fig.add_subplot()
    _grouped(ax, [MODEL_LABEL[m] for m in ms], ["derived", "direct"],
             lambda g, s: v[metric].get((ms[[MODEL_LABEL[m] for m in ms].index(g)], s), np.nan),
             lambda g, s: v[f"{metric}_std"].get((ms[[MODEL_LABEL[m] for m in ms].index(g)], s), 0.0)
             if f"{metric}_std" in v else None,
             labels=["derived from type prediction", "trained directly on Friend/Foe"])
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Friend/Foe: derived vs direct", metric)
    fig.tight_layout()
    return fig


def ablation_bars(ab: pd.DataFrame, metric: str = "accuracy") -> Figure:
    sets = list(dict.fromkeys(ab.feature_set))
    ms = _models(ab)
    v = ab.set_index(["feature_set", "model"])
    fig = Figure(figsize=(max(6.4, 0.9 * len(sets) + 2), 3.8))
    ax = fig.add_subplot()
    _grouped(ax, sets, ms, lambda g, s: v[metric].get((g, s), np.nan),
             (lambda g, s: v[f"{metric}_std"].get((g, s), 0.0)) if f"{metric}_std" in v else None,
             colors=[PALETTE[m] for m in ms], labels=[MODEL_LABEL[m] for m in ms])
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    _style(ax, "Feature-group ablation (classical models)", metric)
    fig.tight_layout()
    return fig


def sample_grid(dt, bundle, per_row: int = 6) -> Figure:
    """One test sample per class, drawn as the CNN sees it (SAR chip or spectrogram), via the contract only."""
    k = len(bundle.class_names)
    idx = [int(np.flatnonzero(bundle.y_test == c)[0]) for c in range(k) if (bundle.y_test == c).any()]
    imgs = dt.to_cnn_input(bundle.X_test[idx])[:, 0]
    rows = int(np.ceil(len(idx) / per_row))
    fig = Figure(figsize=(1.7 * min(per_row, len(idx)), 1.9 * rows))
    for i, (j, im) in enumerate(zip(idx, imgs)):
        ax = fig.add_subplot(rows, min(per_row, len(idx)), i + 1)
        ax.imshow(im, cmap="gray" if dt.name == "sar" else "viridis", origin="upper" if dt.name == "sar" else "lower")
        ax.set_title(bundle.class_names[int(bundle.y_test[j])], fontsize=9)
        ax.set(xticks=[], yticks=[])
    fig.tight_layout()
    return fig
