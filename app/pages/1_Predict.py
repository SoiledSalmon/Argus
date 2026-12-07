import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from radar.core import paths  # noqa: E402
from radar.core.models import make_predictor  # noqa: E402

st.title("Predict")
data, dt, source, split = common.pick()
info = common.run_info(data, source, split)
seed = info["seeds"][0]
b = common.bundle(data, source, split, seed)
if b is None:
    st.stop()
ms = common.models(data, source, split, seed, len(b.class_names))
if not ms:
    st.error(paths.run_hint(data, source, split))
    st.stop()

mode = st.radio("Sample", ["Random test sample", "Generate class C at level L"], horizontal=True)
if mode == "Random test sample":
    key = f"idx_{data}_{source}_{split}"
    if key not in st.session_state or st.button("Pick another sample"):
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

col, _ = st.columns([3, 2])  # keep the sample figure a readable size
col.pyplot(dt.render(x[0]))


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
    rows.append({"model": n, "predicted": b.class_names[k], "confidence": round(float(p[k]), 3),
                 "friend/foe": ff(b.class_names[k]),
                 "direct friend/foe": "—" if pf is None else ("Foe" if pf.argmax() == 1 else "Friend"),
                 "true label": b.class_names[y], "true friend/foe": ff(b.class_names[y])})
    for r in np.argsort(p)[::-1][:3]:
        top3.append({"model": n, "class": b.class_names[r], "probability": float(p[r])})
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.caption("*friend/foe* is mapped from the predicted type; *direct friend/foe* comes from a separate classifier "
           "trained on the grouping itself (standard protocol only).")
st.subheader("Top-3 classes per model")
st.bar_chart(pd.DataFrame(top3), x="class", y="probability", color="model", stack=False, horizontal=True)
st.info(common.FF_NOTE)
