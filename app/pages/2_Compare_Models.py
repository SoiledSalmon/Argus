import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from radar.core import figures, paths  # noqa: E402

st.title("Compare models")
data, dt, source, split = common.pick()
info = common.run_info(data, source, split)
out = paths.results_dir(data, source, split)
f = out / "summary.csv"
common.require(f, data, source, split)
s = pd.read_csv(f)

st.caption(f"{info['source_note']}  \nMean ± std over seeds {info['seeds']}. "
           "Precision, recall and F1 are macro-averaged over classes.")
st.dataframe(common.fmt_mean_std(s, ["model"]), hide_index=True, width="stretch")

chart, side = st.columns([3, 2], gap="large")
metric = side.selectbox("Metric", [c for c in s.columns[1:] if not c.endswith("_std")],
                        format_func=lambda c: common.label(c, common.COL_LABEL))
side.caption("Bars show the mean over seeds; whiskers show ± one standard deviation.")
chart.pyplot(figures.metric_bars(s, metric), width="stretch")

st.subheader("Confusion matrices")
model = st.selectbox("Model", list(s.model), format_func=lambda m: figures.MODEL_LABEL.get(m, m))
c1, c2 = st.columns([3, 2], gap="large")
c1.pyplot(figures.confusion(info["cm"][model], info["class_names"], f"Object type (seed {info['seeds'][0]})"),
          width="stretch")
c2.pyplot(figures.confusion(info["ff_cm"][model], ["Friend", "Foe"], "Friend/Foe (derived)"), width="stretch")

if (out / "ff_direct.csv").exists():
    st.subheader("Friend/Foe: derived from the type prediction vs a direct classifier")
    ff = pd.read_csv(out / "ff_direct.csv")
    chart, side = st.columns([3, 2], gap="large")
    chart.pyplot(figures.ff_compare(ff), width="stretch")
    side.dataframe(common.fmt_mean_std(ff, ["model", "mode"]), hide_index=True, width="stretch")

if (out / "ablation.csv").exists():
    st.subheader("Feature-group ablation (classical models)")
    ab = pd.read_csv(out / "ablation.csv")
    chart, side = st.columns([3, 2], gap="large")
    chart.pyplot(figures.ablation_bars(ab), width="stretch")
    side.caption("`all` uses every feature group, `only:g` one group alone, `minus:g` all but that group.")
    side.dataframe(common.fmt_mean_std(ab, ["feature_set", "model"]), hide_index=True, width="stretch")
st.info(common.FF_NOTE, icon=":material/info:")
