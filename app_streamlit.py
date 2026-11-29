"""Run with python -m streamlit run app_streamlit.py from the project folder."""

import json

import pandas as pd
import streamlit as st

from predictor import DEFAULT_MODEL, SOURCE, form_options, load_bundle, predict, result_title

METRICS = {
    "accuracy": "Accuracy", "precision": "Bad precision", "recall": "Bad recall",
    "f1": "Bad F1", "roc_auc": "ROC-AUC",
}


@st.cache_data
def load_artifacts():
    bundle = load_bundle()
    results = json.loads((SOURCE / "benchmark_results.json").read_text(encoding="utf-8"))
    if bundle["dataset_sha256"] != results["dataset_sha256"]:
        raise ValueError("Model and benchmark results refer to different datasets.")
    return bundle, results


def main():
    st.set_page_config(page_title="Credit Risk Lab", layout="wide")
    st.title("Credit Risk Lab")
    st.caption("CMP6010 academic benchmark · German credit dataset · use synthetic profiles")
    try:
        bundle, results = load_artifacts()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not load the trained artefacts. Run train_models.py first. {error}")
        return

    controls, evaluation = st.columns([1, 2])
    with controls:
        names = list(bundle["models"])
        name = st.selectbox("Model", names, index=names.index(DEFAULT_MODEL))
        cost_rule = False
        if name == DEFAULT_MODEL:
            cost_rule = st.toggle("Use 5:1 cost rule")
    score = results["forest_cost_rule"] if cost_rule else results["models"][name]
    with evaluation:
        st.subheader("Holdout performance")
        st.caption("200 records · 60 bad labels · precision, recall, and F1 use bad as positive")
    for column, (key, label) in zip(st.columns(len(METRICS)), METRICS.items()):
        value = f"{score[key]:.3f}" if key == "roc_auc" else f"{score[key]:.1%}"
        column.metric(label, value)

    with st.expander("Confusion matrix and error costs"):
        st.table(pd.DataFrame(score["confusion_matrix"], index=["Actual good", "Actual bad"],
                              columns=["Predicted good", "Predicted bad"]))
        st.write(f"Illustrative 5:1 error cost · {score['cost_5_to_1']} units")

    st.subheader("Applicant profile")
    profile = st.selectbox("Example profile", ["Custom", *bundle["demo_profiles"]])
    defaults = bundle["demo_profiles"].get(profile, {})
    with st.form(f"applicant-{profile}"):
        fields = {}
        columns = st.columns(3)
        for index, field in enumerate(bundle["features"]):
            column = columns[index % len(columns)]
            if field in bundle["categories"]:
                options = form_options(bundle, field)
                selected = options.index(defaults.get(field, options[0]))
                fields[field] = column.selectbox(field, options, index=selected)
            else:
                lower, upper, median = bundle["ranges"][field]
                fields[field] = column.number_input(field, lower, upper, defaults.get(field, median))
        submitted = st.form_submit_button("Score applicant", type="primary")

    if submitted:
        try:
            result = predict(bundle, name, fields, cost_rule)
        except ValueError as error:
            st.error(str(error))
            return
        notice = st.warning if result["flagged"] else st.success
        notice(result_title(result))
        st.metric("Model score for bad", f"{result['score']:.1%}")
        st.caption(f"Threshold {result['threshold']:.2f} · uncalibrated score · academic demonstration")


if __name__ == "__main__":
    main()
