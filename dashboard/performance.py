"""Summarise one validated run without mixing validation and test scores."""

import streamlit as st

from .bundle import read_results

TITLES = {
    "cnn": "Custom CNN",
    "frozen": "EfficientNet-B0 · frozen",
    "finetune": "EfficientNet-B0 · fine-tuned",
}


def render(folder, detector):
    try:
        validation, test, stress, errors = read_results(folder, detector)
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, OSError):
        st.warning(
            "Evaluation files are incomplete or inconsistent with the model. Metrics are hidden."
        )
        return
    row = test.iloc[0]
    n_positive = int(row.tp + row.fn)
    n_negative = int(row.tn + row.fp)
    st.caption(
        f"{TITLES[detector.stage]}  /  {n_positive + n_negative:,} held-out images  /  {detector.run}"
    )
    scores = [
        ("Test accuracy", f"{row.accuracy:.2%}"),
        ("ROC-AUC", f"{row.roc_auc:.3f}"),
        ("F1 score", f"{row.f1:.2%}"),
        ("Recall", f"{row.recall:.2%}"),
        ("Precision", f"{row.precision:.2%}"),
    ]
    items = "".join(f"<div><small>{key}</small><b>{value}</b></div>" for key, value in scores)
    st.markdown(f'<div class="scoregrid">{items}</div>', unsafe_allow_html=True)
    results, comparison, robustness, diagnostics = st.tabs(
        ["Test results", "Model comparison", "Robustness", "Error analysis"]
    )
    with results:
        st.subheader("Where the model made mistakes")
        st.write(
            f"At a {detector.threshold:.2%} threshold, the model detected {int(row.tp)} of {n_positive} manipulated images. It also flagged {int(row.fp)} of {n_negative} authentic images."
        )
        left, right = st.columns([1.1, 1], gap="large")
        with left:
            st.markdown(
                f"""
<table class="counts" aria-label="Test confusion matrix"><thead><tr><th>Actual class</th><th>Predicted<br>authentic</th><th>Predicted<br>manipulated</th></tr></thead><tbody>
<tr><th>Authentic</th><td class="match">{int(row.tn)}<small>Correct</small></td><td>{int(row.fp)}<small>False positive</small></td></tr>
<tr><th>Manipulated</th><td>{int(row.fn)}<small>False negative</small></td><td class="match">{int(row.tp)}<small>Correct</small></td></tr></tbody></table>
""",
                unsafe_allow_html=True,
            )
        with right:
            for name, value in [
                ("Specificity", row.specificity),
                ("False positive rate", row.fpr),
                ("False negative rate", row.fnr),
                ("Average precision", row.average_precision),
            ]:
                st.markdown(
                    f'<div class="measure">{name}<b>{value:.2%}</b></div>', unsafe_allow_html=True
                )
        st.caption(
            "The positive class is manipulated. These results apply to still images from this test split. Video aggregation has not been independently evaluated."
        )
        with st.expander("ROC and precision–recall curves"):
            st.image(str(folder / "figures/test.png"), width="stretch")
        with st.expander("All test metrics"):
            st.dataframe(test, hide_index=True, width="stretch")
    with comparison:
        st.subheader("Validation by training stage")
        st.write(
            "The highest validation ROC-AUC determines the selected stage. Temperature scaling and threshold selection use validation labels only."
        )
        view = validation[["stage", "accuracy", "roc_auc", "f1", "threshold", "trainable"]].copy()
        view["stage"] = view.stage.map(TITLES)
        for name in ("accuracy", "f1", "threshold"):
            view[name] = view[name].map("{:.2%}".format)
        view.columns = ["Stage", "Accuracy", "ROC-AUC", "F1", "Threshold", "Trainable parameters"]
        st.dataframe(view, hide_index=True, width="stretch")
        st.image(
            str(folder / "figures/training.png"),
            caption="Training and validation loss by epoch",
            width="stretch",
        )
        for stage, title in TITLES.items():
            with st.expander(title):
                st.image(str(folder / f"figures/val_{stage}.png"), width="stretch")
    with robustness:
        import plotly.graph_objects as go

        st.subheader("Sensitivity to image quality")
        field = st.selectbox(
            "Measure", ["Accuracy", "Recall", "Specificity", "F1 score", "ROC-AUC"]
        )
        col = {
            "Accuracy": "accuracy",
            "Recall": "recall",
            "Specificity": "specificity",
            "F1 score": "f1",
            "ROC-AUC": "roc_auc",
        }[field]
        clean = stress.loc[stress.condition == "clean", col].iloc[0]
        ranked = stress[stress.condition != "clean"].sort_values(col, ascending=False)
        minimum = ranked.iloc[-1]
        st.write(
            f"Across {len(ranked)} transformations, {field.lower()} was lowest for **{minimum.condition}** at {minimum[col]:.2%}. The clean reference scored {clean:.2%}."
        )
        fig = go.Figure(
            go.Bar(
                y=ranked.condition,
                x=ranked[col],
                orientation="h",
                marker_color=["#44d9c7" if val >= clean else "#77acfa" for val in ranked[col]],
                hovertemplate="%{y} · %{x:.2%}<extra></extra>",
            )
        )
        fig.add_vline(x=clean, line_dash="dot", line_color="#ffcb88")
        fig.update_layout(
            height=460,
            margin=dict(t=5, b=0, l=0, r=12),
            xaxis=dict(range=[0, 1], tickformat=".0%"),
            yaxis=dict(type="category"),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "The dashed line marks the clean reference. Every transformation uses the same face crops and decision threshold."
        )
        with st.expander("All robustness metrics"):
            st.dataframe(stress, hide_index=True, width="stretch")
    with diagnostics:
        st.subheader("Errors by source and face count")
        st.write(
            "Compare error rates alongside group sizes. Image format, resolution and compression can differ across sources and may influence the model."
        )
        view = errors.copy()
        view.error_rate = view.error_rate.map("{:.2%}".format)
        view.columns = [
            "Source",
            "Format",
            "Faces",
            "Images",
            "Error rate",
            "Mean bits/pixel",
            "Mean width (px)",
        ]
        st.dataframe(view, hide_index=True, width="stretch")
        st.caption(
            "The largest detected face is scored. Small groups are particularly sensitive to individual mistakes."
        )
