from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from stl10_ssl.config import CLASS_NAMES, RESULTS_ROOT

st.set_page_config(page_title="STL-10 Self-Supervised Learning", page_icon="", layout="wide")


def load_results() -> tuple[dict | None, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    evaluation_path = RESULTS_ROOT / "evaluation.json"
    if not evaluation_path.exists():
        return None, None, None, None
    return (
        json.loads(evaluation_path.read_text(encoding="utf-8")),
        pd.read_csv(RESULTS_ROOT / "pretraining_loss.csv"),
        pd.read_csv(RESULTS_ROOT / "class_metrics.csv"),
        pd.read_csv(RESULTS_ROOT / "embedding_sample.csv"),
    )


def need_results(summary: dict | None) -> bool:
    if summary is None:
        st.info("No local run results yet. Download the public data and run `python run_pipeline.py --download --smoke` first.")
        return True
    return False


summary, losses, class_metrics, embeddings = load_results()
page = st.sidebar.radio("Page", ["Overview", "Pretraining", "Linear Probe", "Representation Explorer", "Methodology"])

if page == "Overview":
    st.title("STL-10 Self-Supervised Representation Learning")
    st.caption("Masked convolutional autoencoder pretraining with a frozen linear probe")
    if not need_results(summary):
        ssl = summary["masked_autoencoder_linear_probe"]
        baseline = summary["random_encoder_linear_probe"]
        left, middle, right = st.columns(3)
        left.metric("Linear-probe accuracy", ssl["accuracy"])
        middle.metric("Linear-probe macro F1", ssl["macro_f1"])
        right.metric("Pretraining images", f"{summary['unlabeled_examples_used']:,}")
        comparison = pd.DataFrame(
            {"representation": ["Random encoder", "Masked autoencoder"], "accuracy": [baseline["accuracy"], ssl["accuracy"]], "macro_f1": [baseline["macro_f1"], ssl["macro_f1"]]}
        )
        st.plotly_chart(px.bar(comparison.melt(id_vars="representation"), x="representation", y="value", color="variable", barmode="group", title="Frozen representation comparison"), width="stretch")
        st.caption(f"CPU/GPU device: {summary['device']} | Pretraining time: {summary['pretraining_seconds']} seconds")

elif page == "Pretraining":
    st.title("Masked Reconstruction")
    if not need_results(summary):
        st.plotly_chart(px.line(losses, x="epoch", y="masked_mse", markers=True, title="Masked-pixel reconstruction loss"), width="stretch")
        st.dataframe(losses, width="stretch", hide_index=True)
        cfg = summary["run_config"]
        st.caption(f"Image size {cfg['image_size']}px | Patch size {cfg['patch_size']}px | Mask ratio {cfg['mask_ratio']:.0%} | Seed {cfg['seed']}")

elif page == "Linear Probe":
    st.title("Locked Test Evaluation")
    if not need_results(summary):
        matrix = summary["masked_autoencoder_linear_probe"]["confusion_matrix"]
        figure = go.Figure(go.Heatmap(z=matrix, x=CLASS_NAMES, y=CLASS_NAMES, colorscale="Blues"))
        figure.update_layout(xaxis_title="Predicted class", yaxis_title="True class", title="Confusion matrix")
        st.plotly_chart(figure, width="stretch")
        columns = [column for column in ["label", "precision", "recall", "f1-score", "support"] if column in class_metrics]
        st.dataframe(class_metrics[class_metrics["label"].isin(CLASS_NAMES)][columns], width="stretch", hide_index=True)

elif page == "Representation Explorer":
    st.title("PCA of Frozen Encoder Features")
    if not need_results(summary):
        selected = st.multiselect("Classes", CLASS_NAMES, default=CLASS_NAMES)
        frame = embeddings[embeddings["label"].map(lambda value: CLASS_NAMES[int(value)]).isin(selected)].copy()
        if frame.empty:
            st.warning("Choose at least one class to plot embeddings.")
        else:
            frame["class"] = frame["label"].map(lambda value: CLASS_NAMES[int(value)])
            st.plotly_chart(px.scatter(frame, x="pc1", y="pc2", color="class", symbol="prediction", opacity=0.7, title="Test-set embeddings (seeded sample)"), width="stretch")

else:
    st.title("Methodology")
    st.markdown("""
    **Data.** The project downloads STL-10 directly from its official source. The 100,000-image unlabeled split supports representation pretraining; fold 0 of the labeled training split trains the linear probe; the official test split remains locked until final evaluation.

    **Model.** A compact masked convolutional autoencoder receives an image with 50% of grid patches hidden and minimizes MSE only on masked pixels. Its encoder is frozen for a multinomial logistic-regression probe.

    **Boundary.** This is an explanatory, reproducible portfolio study, not a claim of state-of-the-art performance, a deployment recommendation, or a causal conclusion.
    """)
    st.code("python run_pipeline.py --download --smoke\nstreamlit run app.py", language="bash")
