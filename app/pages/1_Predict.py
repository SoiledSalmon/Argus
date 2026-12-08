import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import altair as alt  # noqa: E402
import common  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from radar.core import paths  # noqa: E402
from radar.core.figures import MODEL_LABEL, PALETTE  # noqa: E402
from radar.core.models import make_predictor  # noqa: E402

st.title("Predict")
st.caption("Every saved model classifies the same sample: its object type, confidence and Friend/Foe.")
data, dt, source, split = common.pick()
info = common.run_info(data, source, split)
seed = info["seeds"][0]
b = common.bundle(data, source, split, seed)
if b is None:
    st.stop()
ms = common.models(data, source, split, seed, len(b.class_names))
if not ms:
    st.error(paths.run_hint(data, source, split, what="models"))
    st.stop()

left, right = st.columns([2, 3], gap="large")
with left:
    mode = st.radio("Sample", ["Random test sample", "Generate class C at level L"], horizontal=True)
    if mode == "Random test sample":
        key = f"idx_{data}_{source}_{split}"
        if st.button("Pick another sample", icon=":material/shuffle:") or key not in st.session_state:
            st.session_state[key] = int(np.random.default_rng().integers(len(b.y_test)))
        i = st.session_state[key]
        x, y = b.X_test[i:i + 1], int(b.y_test[i])
        st.caption(f"Test sample #{i}")
    else:
        c = st.selectbox("Class C", b.class_names)
        level = st.select_slider(f"Level L ({dt.perturbation})", options=dt.levels)
        cand = np.flatnonzero(b.y_test == b.class_names.index(c))
        j = st.slider("Variant", 0, len(cand) - 1, 0) if len(cand) > 1 else 0
        i, y = int(cand[j]), b.class_names.index(c)
        clean = b.X_test_clean is not None
        x = dt.perturb((b.X_test_clean if clean else b.X_test)[i:i + 1], level, seed=i)
        st.caption(f"Clean test sample #{i} of {c} at {dt.perturbation} = {level}"
                   + ("" if clean else " (added noise on a real sample)"))

    st.pyplot(dt.render(x[0]))
    st.markdown(f"**True label:** {b.class_names[y]} ({'Foe' if b.class_names[y] in b.foe_classes else 'Friend'})")


def ff(name: str) -> str:
    return "Foe" if name in b.foe_classes else "Friend"


ffm = common.ff_models(data, source, split, seed)
rows, top3 = [], []
for n, m in ms.items():
    try:
        p = make_predictor(dt, n, m)(x)[0]
        pf = make_predictor(dt, n, ffm[n])(x)[0] if n in ffm else None
    except ValueError:  # saved model was trained by an older code version (e.g. different feature count)
        st.error(f"The saved {n} model was trained by an older version of the code. "
                 f"Re-run: python -m radar.core.run --data {data} --source {source} --split {split}")
        st.stop()
    k = int(p.argmax())
    rows.append({"model": MODEL_LABEL.get(n, n), "predicted": b.class_names[k], "confidence": round(float(p[k]), 3),
                 "friend/foe": ff(b.class_names[k]),
                 "direct friend/foe": "—" if pf is None else ("Foe" if pf.argmax() == 1 else "Friend"),
                 "correct": k == y})
    for rank, r in enumerate(np.argsort(p)[::-1][:3]):
        top3.append({"model": MODEL_LABEL.get(n, n), "key": n, "rank": rank, "class": b.class_names[r],
                     "probability": float(p[r])})

with right:
    st.subheader("Predictions")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "model": "Model", "predicted": "Predicted",
        "confidence": st.column_config.NumberColumn("Confidence", format="%.3f"),
        "friend/foe": "Friend/Foe", "direct friend/foe": "Direct Friend/Foe",
        "correct": st.column_config.CheckboxColumn("Type correct")})
    st.caption("Friend/Foe is mapped from the predicted type. Direct Friend/Foe comes from a separate classifier "
               "trained on the grouping itself (standard protocol only; otherwise shown as —).")
    st.subheader("Top-3 classes per model")
    t3 = pd.DataFrame(top3)
    keys = list(dict.fromkeys(t3.key))
    st.altair_chart(alt.Chart(t3).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("probability:Q", title="Probability", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("class:N", title=None, sort=alt.EncodingSortField("rank")),
        color=alt.Color("key:N", legend=None, scale=alt.Scale(domain=keys, range=[PALETTE.get(k, "#888") for k in keys])),
        row=alt.Row("model:N", title=None, sort=[MODEL_LABEL.get(k, k) for k in keys],
                    header=alt.Header(labelAngle=0, labelAlign="left", labelFontWeight="bold")),
        tooltip=["model", "class", alt.Tooltip("probability:Q", format=".3f")],
    ).properties(height=72).resolve_scale(y="independent"), width="stretch")  # each model: its own top-3 labels
st.info(common.FF_NOTE, icon=":material/info:")
