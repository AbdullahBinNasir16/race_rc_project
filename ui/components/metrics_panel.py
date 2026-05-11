"""
metrics_panel.py
================
Reusable Streamlit component for displaying Model A and Model B metrics.
Used by app.py Screen 4 (Analytics Dashboard).
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import streamlit as st


def render_model_a_metrics(log: list):
    """
    Render Model A session metrics: accuracy, latency, confusion matrix.

    Parameters
    ----------
    log : list of dicts from st.session_state.inference_log
    """
    if not log:
        st.info("No inferences run yet. Submit a passage from Article Input first.")
        return

    log_df = pd.DataFrame(log)
    n = len(log_df)
    correct_runs = log_df["correct_flag"].sum() if "correct_flag" in log_df.columns else 0
    accuracy = correct_runs / n if n > 0 else 0
    avg_latency = log_df["latency_ms"].mean() if "latency_ms" in log_df.columns else 0

    # SC4-01 — metrics row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Inferences", n)
    col2.metric("Session Accuracy", f"{accuracy:.1%}")
    col3.metric("Avg Latency (ms)", f"{avg_latency:.0f}")
    col4.metric("Correct Predictions", int(correct_runs))

    st.divider()

    # SC4-02 — Confusion Matrix
    if "predicted" in log_df.columns and "correct" in log_df.columns:
        known = log_df[log_df["correct"] != "?"]
        if len(known) >= 2:
            from sklearn.metrics import confusion_matrix
            labels = ["A", "B", "C", "D"]
            cm = confusion_matrix(known["correct"], known["predicted"], labels=labels)
            fig_cm = ff.create_annotated_heatmap(
                z=cm, x=labels, y=labels,
                colorscale="Blues",
                annotation_text=cm.astype(str),
                showscale=True,
            )
            fig_cm.update_layout(
                title="Session Confusion Matrix (Actual vs Predicted)",
                xaxis_title="Predicted",
                yaxis_title="Actual",
                height=350,
            )
            st.plotly_chart(fig_cm, use_container_width=True)

    # SC4-04 — Latency chart
    if "latency_ms" in log_df.columns and len(log_df) > 1:
        fig_lat = px.line(
            log_df.reset_index(), x="index", y="latency_ms",
            title="Inference Latency per Request (ms)",
            labels={"index": "Request #", "latency_ms": "Latency (ms)"},
            markers=True,
            color_discrete_sequence=["#2196F3"],
        )
        fig_lat.update_layout(height=280)
        st.plotly_chart(fig_lat, use_container_width=True)


def render_model_b_info():
    """
    Render Model B static metrics reference table (SC4-03).
    Live metrics are computed during training; this panel shows the reference.
    """
    st.subheader("Model B — Distractor & Hint Generation")
    st.info(
        "Model B metrics are computed during training. "
        "Run `python src/model_b_train.py` and check the console for live numbers."
    )
    st.markdown("""
**Distractor Generation Metrics (MB-EV-01 to MB-EV-09):**

| Metric | Description |
|---|---|
| **Precision** | Fraction of generated distractors that are plausible but ≠ correct answer |
| **Recall** | Fraction of reference wrong options recovered by the ranker |
| **F1 Score** | Harmonic mean of Precision and Recall |
| **Accuracy** | Top-ranked distractor is not the correct answer |
| **BLEU-1** | Unigram overlap with original wrong options |
| **Pairwise Diversity** | Avg cosine distance between the 3 generated distractors |

**Hint Generation Metrics (MB-EV-06, MB-EV-07):**

| Metric | Description |
|---|---|
| **Hint R²** | Regression fit of hint scorer vs gold cosine similarity |
| **Precision@3** | Fraction of top-3 hint sentences containing the correct answer text |

**Distractor Approaches implemented:**
- **ML Ranker (MB-DR-03)**: Logistic Regression + Random Forest trained on OHE/TF-IDF features
- **Frequency-Based (MB-DA-02)**: High-frequency content-word substitution
- **Rule-Based Hints (MB-DA-03)**: Bag-of-important-words overlap heuristic
    """)


def render_session_log(log: list):
    """
    Render the session inference log table with export button (SC4-05, SC4-06).
    """
    if not log:
        st.info("No inferences logged yet.")
        return

    log_df = pd.DataFrame(log)
    st.dataframe(log_df, use_container_width=True)

    csv = log_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Export Log to CSV",
        data=csv,
        file_name="session_log.csv",
        mime="text/csv",
    )
