import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from radar.core import paths  # noqa: E402
from radar.registry import DATA_TYPES  # noqa: E402


def _best(data: str, source: str, split: str) -> str:
    s = pd.read_csv(paths.results_dir(data, source, split) / "summary.csv").sort_values("accuracy").iloc[-1]
    return (f"**Best on {common.label(split, common.SPLIT_LABEL).lower()} protocol:** "
            f"{common.label(s.model, common.MODEL_LABEL)}, accuracy {s.accuracy:.3f} ± {s.get('accuracy_std', 0):.3f}")


def overview() -> None:
    st.title("Argus: radar target classification")
    lead, note = st.columns([3, 2], gap="large")
    lead.markdown(
        "Classifies radar targets by **object type** and by **Friend/Foe** from two kinds of input: SAR image "
        "chips (real MSTAR and SAMPLE data, plus synthetic chips) and raw radar waveforms. It compares SVM, "
        "Random Forest and XGBoost on handcrafted features with CNNs, across several experimental protocols and "
        "under added noise.\n\n"
        "Open **Predict**, **Compare models** or **Robustness**; each lets you pick a data type, source and "
        "protocol in the sidebar. Every number here was produced by `python -m radar.core.run --final`; this "
        "app only loads saved models and results."
    )
    note.info(common.FF_NOTE, icon=":material/info:")

    st.header("Datasets")
    cards = [(d, s, sps) for d in DATA_TYPES for s, sps in common._with_results(d).items()]
    if not cards:
        st.error("No saved results yet. Run: python -m radar.core.run --final")
    for row in range(0, len(cards), 2):
        for col, (data, source, splits) in zip(st.columns(2, gap="medium"), cards[row:row + 2]):
            info = json.loads((paths.results_dir(data, source, splits[0]) / "metrics.json").read_text())
            with col.container(border=True):
                st.subheader(f"{common.label(data, common.DATA_LABEL)} · {common.label(source, common.SOURCE_LABEL)}")
                st.markdown(
                    f"{_best(data, source, splits[0])}  \n"
                    f"**{len(info['class_names'])} classes:** {', '.join(info['class_names'])}  \n"
                    f"**Protocols:** {', '.join(f'`{s}`' for s in splits)}  \n"
                    f"**{splits[0]} split:** {info['n_train']} train / {info['n_test']} test samples, "
                    f"seeds {info['seeds']}  \n"
                    f"**Friend/Foe:** {info['foe_note']}"
                )
                st.caption(info["source_note"])
                grid = paths.root() / "results" / "figures" / f"{data}_{source}_samples.png"
                if grid.exists():
                    st.image(str(grid), caption="One test sample per class, as the CNN sees it")


st.set_page_config(page_title="Argus: radar target classification", page_icon=":material/radar:", layout="wide")
st.navigation([
    st.Page(overview, title="Overview", icon=":material/radar:", default=True),
    st.Page("pages/1_Predict.py", title="Predict", icon=":material/target:"),
    st.Page("pages/2_Compare_Models.py", title="Compare models", icon=":material/leaderboard:"),
    st.Page("pages/3_Robustness.py", title="Robustness", icon=":material/ssid_chart:"),
]).run()
