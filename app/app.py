import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import streamlit as st  # noqa: E402

from radar.core import paths  # noqa: E402
from radar.registry import DATA_TYPES  # noqa: E402

st.set_page_config(page_title="Argus: radar target classification")
st.title("Argus: radar target classification")
st.write(
    "Classifies radar targets by **object type** and by **Friend/Foe** from two kinds of input: SAR image chips "
    "(real MSTAR and SAMPLE data, plus synthetic chips) and raw radar waveforms. It compares SVM, Random Forest "
    "and XGBoost on handcrafted features with CNNs, across several experimental protocols and under added noise. "
    "Pick a data type, source and protocol in the sidebar, then open **Predict**, **Compare Models** or "
    "**Robustness**. Every number here was produced by `python -m radar.core.run --final`; this app only loads "
    "saved models and results."
)
st.info(common.FF_NOTE)

st.header("Datasets")
for data, dt in DATA_TYPES.items():
    for source, splits in common._with_results(data).items():
        info = json.loads((paths.results_dir(data, source, splits[0]) / "metrics.json").read_text())
        with st.container(border=True):
            st.subheader(f"{data.upper()} · {source}")
            st.markdown(
                f"**{len(info['class_names'])} classes:** {', '.join(info['class_names'])}  \n"
                f"**Protocols with results:** {', '.join(f'`{s}`' for s in splits)}  \n"
                f"**{splits[0]} split:** {info['n_train']} train / {info['n_test']} test samples, "
                f"seeds {info['seeds']}  \n"
                f"**Friend/Foe:** {info['foe_note']}"
            )
            st.caption(info["source_note"])
            grid = paths.root() / "results" / "figures" / f"{data}_{source}_samples.png"
            if grid.exists():
                st.image(str(grid), caption="One test sample per class, as the CNN sees it")
if not any(common._with_results(d) for d in DATA_TYPES):
    st.error("No saved results yet. Run: python -m radar.core.run --final")
