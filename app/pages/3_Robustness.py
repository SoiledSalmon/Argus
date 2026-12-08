import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from radar.core import figures, paths  # noqa: E402

st.title("Robustness")
data, dt, source, split = common.pick()
info = common.run_info(data, source, split)
f = paths.results_dir(data, source, split) / "robustness.csv"
common.require(f, data, source, split)
r = pd.read_csv(f)

st.caption("How accuracy holds up as the input degrades, and how it changes when the test set differs from "
           "the training set.")
st.subheader(f"Accuracy vs {info['perturbation']}")
chart, side = st.columns([3, 2], gap="large")
metric = side.radio("Metric", ["accuracy", "ff_accuracy"], horizontal=True,
                    format_func=lambda c: common.label(c, common.COL_LABEL))
x_label = info["perturbation"] + (" (added noise)" if info["added_noise"] else "")
chart.pyplot(figures.robustness_curves(r, metric, x_label), width="stretch")
side.caption(f"Mean ± std over seeds {info['seeds']}. " + (
    "Noise is added on top of real samples." if info["added_noise"]
    else "Each level is applied to noise-free copies of the test samples, so the level is absolute."))

bd_file = paths.results_dir(data, source, split) / "breakdown.csv"
bd = pd.read_csv(bd_file) if bd_file.exists() else pd.DataFrame()
if bd.empty:
    st.caption("This source has no per-sample metadata (such as aspect angle or SNR) to break results down by.")
else:
    st.subheader("Accuracy by sample property")
    chart, side = st.columns([3, 2], gap="large")
    key = side.selectbox("Break down unperturbed test accuracy by", sorted(bd.key.unique()))
    side.caption("Test samples from every seed are pooled, then binned once.")
    chart.pyplot(figures.breakdown_bars(bd, key), width="stretch")

splits = common._with_results(data).get(source, [])
if len(splits) > 1:
    st.subheader(f"Protocol comparison: {common.label(source, common.SOURCE_LABEL)}")
    chart, side = st.columns([3, 2], gap="large")
    chart.pyplot(figures.protocol_compare(
        {sp: pd.read_csv(paths.results_dir(data, source, sp) / "summary.csv") for sp in splits}), width="stretch")
    side.caption("Same models, different train/test protocols: unseen aspect angles, other depression angles, "
               "simulated-to-real or low SNR. The drop from `standard` measures how well each model generalises.")
st.info(common.FF_NOTE, icon=":material/info:")
