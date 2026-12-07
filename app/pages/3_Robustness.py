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

metric = st.radio("Metric", ["accuracy", "ff_accuracy"], horizontal=True)
x_label = info["perturbation"] + (" (added noise)" if info["added_noise"] else "")
st.pyplot(figures.robustness_curves(r, metric, x_label))
st.caption(f"Mean ± std over seeds {info['seeds']}. " + (
    "Noise is added on top of real samples." if info["added_noise"]
    else "Each level is applied to noise-free copies of the test samples, so the level is absolute."))

bd_file = paths.results_dir(data, source, split) / "breakdown.csv"
bd = pd.read_csv(bd_file) if bd_file.exists() else pd.DataFrame()
if bd.empty:
    st.caption("This source has no per-sample metadata (such as aspect angle or SNR) to break results down by.")
else:
    key = st.selectbox("Break down unperturbed test accuracy by", sorted(bd.key.unique()))
    st.pyplot(figures.breakdown_bars(bd, key))

splits = common._with_results(data).get(source, [])
if len(splits) > 1:
    st.subheader(f"Protocol comparison: {source}")
    st.pyplot(figures.protocol_compare(
        {sp: pd.read_csv(paths.results_dir(data, source, sp) / "summary.csv") for sp in splits}))
    st.caption("Same models, different train/test protocols: unseen aspect angles, other depression angles, "
               "simulated-to-real or low SNR. The drop from `standard` measures how well each model generalises.")
st.info(common.FF_NOTE)
