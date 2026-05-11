"""
app.py
======
Streamlit UI for the RACE Intelligent Reading Comprehension & Quiz Generation System.

Screens:
  1. Article Input        (SC1-01 … SC1-05)
  2. Quiz View            (SC2-01 … SC2-06)
  3. Hint Panel           (SC3-01 … SC3-05)
  4. Analytics Dashboard  (SC4-01 … SC4-07)

Run:
    streamlit run ui/app.py
"""

# ── st.set_page_config MUST be the FIRST Streamlit call  (UI-01) ─────────────
import streamlit as st

st.set_page_config(
    page_title="RACE Reading Comprehension System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

import os
import sys
import time
import random
import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Import reusable UI components
try:
    from ui.components.metrics_panel import (
        render_model_a_metrics, render_model_b_info, render_session_log
    )
    from ui.components.quiz_card import render_passage_excerpt, render_question_block
    _COMPONENTS_AVAILABLE = True
except ImportError:
    _COMPONENTS_AVAILABLE = False

# ──────────────────────────────────────────────────────────────────────────────
# Cached resource loaders  (UI-02, UI-05)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_inference_engine():
    """Load all models once at startup."""
    try:
        from inference import RACEInference
        return RACEInference()
    except Exception as e:
        st.warning(f"⚠️ Models not yet trained. Running in demo mode. ({e})")
        return None


@st.cache_data
def load_test_data():
    """Load the RACE test split for 'Load Random Sample'."""
    path = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "test.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df = df.dropna(subset=["article", "question", "A", "B", "C", "D", "answer"])
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ──────────────────────────────────────────────────────────────────────────────

def init_state():
    defaults = {
        "article":        "",
        "question":       "",
        "options":        ["", "", "", ""],
        "correct_option": None,      # index 0-3
        "distractors":    [],
        "hints":          ["", "", ""],
        "hints_revealed": 0,
        "answer_revealed": False,
        "user_selection": None,
        "result_checked": False,
        "inference_log":  [],        # list of dicts for analytics
        "model_choice":   "ensemble",
        "current_screen": "input",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()
engine = load_inference_engine()
test_df = load_test_data()

OPTION_LABELS = ["A", "B", "C", "D"]

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar navigation  (UI-03)
# ──────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/1/1d/Nu.svg/200px-Nu.svg.png",
             width=60)
    st.title("📚 RACE RC System")
    st.caption("AI | BS(CS) Spring 2026 | NUCES FAST")
    st.divider()

    screen = st.radio(
        "Navigation",
        ["📄 Article Input", "❓ Quiz View", "💡 Hint Panel", "📊 Analytics"],
        index=["📄 Article Input", "❓ Quiz View", "💡 Hint Panel", "📊 Analytics"].index(
            {"input":     "📄 Article Input",
             "quiz":      "❓ Quiz View",
             "hints":     "💡 Hint Panel",
             "analytics": "📊 Analytics"}.get(st.session_state.current_screen, "📄 Article Input")
        ),
    )
    st.divider()

    st.subheader("Settings")
    st.session_state.model_choice = st.selectbox(
        "Model A Verifier",
        ["ensemble", "lr", "svm", "rf"],
        index=0,
        help="Which Model A classifier to use for answer verification.",
    )
    st.caption("⚠️ All AI-generated content. May contain errors.")

# Map screen name
screen_map = {
    "📄 Article Input": "input",
    "❓ Quiz View":      "quiz",
    "💡 Hint Panel":    "hints",
    "📊 Analytics":     "analytics",
}
st.session_state.current_screen = screen_map[screen]


# ──────────────────────────────────────────────────────────────────────────────
# Helper: run full inference
# ──────────────────────────────────────────────────────────────────────────────

def run_inference(article: str, question: str = None, options: list = None,
                  correct_answer: str = None, correct_option_idx: int = None):
    """Run models and update session state."""
    if engine is None:
        # Demo mode fallback
        sentences = [s.strip() for s in article.replace(".", ".\n").split("\n") if len(s) > 30]
        q = question or (f"What does the passage say about '{sentences[0][:30]}...'?" if sentences else "What is the main idea?")
        ca = correct_answer or (sentences[0][:60] if sentences else "The main idea")
        distractors = ["An unrelated fact", "Another topic", "Something else entirely"]
        st.session_state.update({
            "question":       q,
            "options":        [ca] + distractors,
            "correct_option": 0,
            "distractors":    distractors,
            "hints":          [
                "Think about what the passage discusses overall.",
                "Look for specific details mentioned near the beginning.",
                f"The answer relates to: '{ca[:40]}…'",
            ],
            "hints_revealed":  0,
            "answer_revealed": False,
            "user_selection":  None,
            "result_checked":  False,
        })
        return

    result = engine.run(
        article        = article,
        question       = question,
        options        = options,
        correct_answer = correct_answer,
        model          = st.session_state.model_choice,
    )

    gen_question = question or result["question"]
    gen_options  = options  or result["options"]

    # Correct option index: from dataset if available, else model prediction
    if correct_option_idx is not None:
        correct_idx = correct_option_idx
    else:
        correct_idx = result["verification"]["predicted_label"]

    hints = result["hints"]

    # Log for analytics  (SC4-01 … SC4-06)
    log_entry = {
        "timestamp":    datetime.datetime.now().strftime("%H:%M:%S"),
        "question":     gen_question[:60],
        "model":        st.session_state.model_choice,
        "predicted":    OPTION_LABELS[result["verification"]["predicted_label"]],
        "correct":      OPTION_LABELS[correct_idx] if correct_option_idx is not None else "?",
        "latency_ms":   round(result["total_latency_ms"], 1),
        "correct_flag": result["verification"]["predicted_label"] == correct_idx,
    }
    st.session_state.inference_log.append(log_entry)

    st.session_state.update({
        "question":       gen_question,
        "options":        gen_options,
        "correct_option": correct_idx,
        "distractors":    gen_options[1:] if correct_option_idx is None else result.get("distractors", []),
        "hints":          hints,
        "hints_revealed":  0,
        "answer_revealed": False,
        "user_selection":  None,
        "result_checked":  False,
    })


# ──────────────────────────────────────────────────────────────────────────────
# SCREEN 1 — Article Input
# ──────────────────────────────────────────────────────────────────────────────

if st.session_state.current_screen == "input":
    st.title("📄 Article Input")
    st.caption("Paste a reading passage or load a random sample from the RACE dataset.")
    st.divider()

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("🎲 Load Random Sample", use_container_width=True):
            if test_df is not None and len(test_df) > 0:
                row = test_df.sample(1).iloc[0]
                st.session_state.article  = row["article"]
                # Pre-populate question and options from dataset
                st.session_state._loaded_row = row.to_dict()
                st.success("Loaded a random RACE sample.")
            else:
                st.error("Test data not found. Add test.csv to data/raw/.")

    with col1:
        article_input = st.text_area(
            "Reading Passage",
            value=st.session_state.article,
            height=280,
            placeholder="Paste an article or reading passage here …",
            help="Minimum ~3 sentences for best results.",
        )
        st.session_state.article = article_input

    st.divider()

    # Option: use RACE question/answer or auto-generate
    use_race_qa = False
    loaded_row = getattr(st.session_state, "_loaded_row", None)
    if loaded_row:
        use_race_qa = st.checkbox("Use original RACE question & options (recommended)", value=True)

    submit_col, _ = st.columns([1, 3])
    with submit_col:
        submitted = st.button("🚀 Submit & Analyse", use_container_width=True, type="primary")

    if submitted:
        if not article_input.strip():
            st.error("⚠️ Please enter a reading passage before submitting.")   # SC1-05
        else:
            with st.spinner("Running Model A + Model B … (may take a few seconds)"):  # SC1-04
                if use_race_qa and loaded_row:
                    opt_map = {"A": 0, "B": 1, "C": 2, "D": 3}
                    opts = [loaded_row[o] for o in ["A", "B", "C", "D"]]
                    correct_idx = opt_map[loaded_row["answer"]]
                    run_inference(
                        article            = article_input,
                        question           = loaded_row["question"],
                        options            = opts,
                        correct_option_idx = correct_idx,
                    )
                else:
                    run_inference(article=article_input)

            st.success("✅ Analysis complete! Navigate to **Quiz View** to answer the question.")
            st.session_state.current_screen = "quiz"
            st.rerun()


# ──────────────────────────────────────────────────────────────────────────────
# SCREEN 2 — Quiz View
# ──────────────────────────────────────────────────────────────────────────────

elif st.session_state.current_screen == "quiz":
    st.title("❓ Quiz View")
    st.divider()

    if not st.session_state.question:
        st.info("No question generated yet. Go to **Article Input** and submit a passage.")
    else:
        st.subheader("📖 Passage (excerpt)")
        excerpt = st.session_state.article[:600] + ("…" if len(st.session_state.article) > 600 else "")
        st.markdown(f"> {excerpt}")
        st.divider()

        # SC2-01
        st.subheader("❓ Question")
        st.markdown(f"**{st.session_state.question}**")

        # SC2-02 / SC2-03
        st.subheader("Choose your answer:")
        options = st.session_state.options
        if len(options) < 4:
            options = (options + ["Option"] * 4)[:4]

        user_answer = st.radio(
            "Options",
            [f"{OPTION_LABELS[i]}. {options[i]}" for i in range(4)],
            index=st.session_state.user_selection if st.session_state.user_selection is not None else 0,
            label_visibility="collapsed",
        )
        selected_idx = OPTION_LABELS.index(user_answer[0])
        st.session_state.user_selection = selected_idx

        # SC2-04
        check_col, hint_col = st.columns(2)
        with check_col:
            if st.button("✅ Check Answer", use_container_width=True, type="primary"):
                st.session_state.result_checked = True

        with hint_col:
            if st.button("💡 Get a Hint", use_container_width=True):
                st.session_state.current_screen = "hints"
                st.rerun()

        # SC2-05 / SC2-06 — colour-coded result
        if st.session_state.result_checked:
            correct_idx = st.session_state.correct_option
            is_correct = selected_idx == correct_idx

            if is_correct:
                st.success(f"✅ Correct! The answer is **{OPTION_LABELS[correct_idx]}. {options[correct_idx]}**")
            else:
                st.error(
                    f"❌ Incorrect. You selected **{OPTION_LABELS[selected_idx]}**. "
                    f"The correct answer is **{OPTION_LABELS[correct_idx]}. {options[correct_idx]}**"
                )

            # Explanation
            hints = st.session_state.hints
            st.info(f"💬 **Explanation:** {hints[2] if hints and hints[2] else 'Re-read the passage for the relevant detail.'}")


# ──────────────────────────────────────────────────────────────────────────────
# SCREEN 3 — Hint Panel
# ──────────────────────────────────────────────────────────────────────────────

elif st.session_state.current_screen == "hints":
    st.title("💡 Hint Panel")
    st.caption("Graduated hints guide you to the answer without revealing it.")
    st.divider()

    if not st.session_state.question:
        st.info("No question available. Go to **Article Input** and submit a passage first.")
    else:
        st.markdown(f"**Question:** {st.session_state.question}")
        st.divider()

        hints = st.session_state.hints
        if not hints or len(hints) < 3:
            hints = [
                "Think about the overall topic of the passage.",
                "Look for specific keywords related to the question.",
                "Find the sentence that directly addresses the question.",
            ]

        n_revealed = st.session_state.hints_revealed

        # SC3-01 — collapsible hints
        with st.expander("💡 Hint 1 — General Clue", expanded=(n_revealed >= 1)):
            if n_revealed >= 1:
                st.markdown(f"*{hints[0]}*")   # SC3-02
            else:
                st.markdown("_Click 'Reveal Next Hint' below to unlock._")

        with st.expander("💡 Hint 2 — More Specific", expanded=(n_revealed >= 2)):
            if n_revealed >= 2:
                st.markdown(f"*{hints[1]}*")   # SC3-03
            else:
                st.markdown("_Unlock Hint 1 first._")

        with st.expander("💡 Hint 3 — Near-Explicit", expanded=(n_revealed >= 3)):
            if n_revealed >= 3:
                st.markdown(f"*{hints[2]}*")   # SC3-04
            else:
                st.markdown("_Unlock Hint 2 first._")

        st.divider()
        btn_col1, btn_col2 = st.columns(2)

        with btn_col1:
            if n_revealed < 3:
                if st.button(f"🔓 Reveal Hint {n_revealed + 1}", use_container_width=True):
                    st.session_state.hints_revealed += 1
                    st.rerun()
            else:
                st.success("All hints revealed!")

        # SC3-05 — Reveal Answer only after all 3 hints
        with btn_col2:
            if n_revealed >= 3:
                if st.button("🎯 Reveal Answer", use_container_width=True, type="primary"):
                    st.session_state.answer_revealed = True

        if st.session_state.answer_revealed:
            correct_idx = st.session_state.correct_option
            options = st.session_state.options
            if correct_idx is not None and options:
                st.balloons()
                st.success(
                    f"**The correct answer is: {OPTION_LABELS[correct_idx]}. "
                    f"{options[correct_idx]}**"
                )


# ──────────────────────────────────────────────────────────────────────────────
# SCREEN 4 — Analytics Dashboard
# ──────────────────────────────────────────────────────────────────────────────

elif st.session_state.current_screen == "analytics":
    st.title("📊 Analytics Dashboard")
    st.caption("⚠️ All content is AI-generated. Review before use.")
    st.divider()

    log = st.session_state.inference_log

    tabs = st.tabs(["Model A Metrics", "Model B Metrics", "Session Log"])

    with tabs[0]:
        st.subheader("Model A — Answer Verification Performance")
        if _COMPONENTS_AVAILABLE:
            render_model_a_metrics(log)
        else:
            if not log:
                st.info("No inferences run yet. Submit a passage from Article Input first.")
            else:
                log_df = pd.DataFrame(log)
                n = len(log_df)
                correct_runs = log_df["correct_flag"].sum() if "correct_flag" in log_df.columns else 0
                accuracy = correct_runs / n if n > 0 else 0
                avg_latency = log_df["latency_ms"].mean() if "latency_ms" in log_df.columns else 0
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Inferences", n)
                col2.metric("Session Accuracy", f"{accuracy:.1%}")
                col3.metric("Avg Latency (ms)", f"{avg_latency:.0f}")
                col4.metric("Model", st.session_state.model_choice.upper())

    with tabs[1]:
        if _COMPONENTS_AVAILABLE:
            render_model_b_info()
        else:
            st.subheader("Model B — Distractor & Hint Generation")
            st.info("Model B metrics are computed during training. Run `python src/model_b_train.py`.")

    with tabs[2]:
        st.subheader("Session Inference Log")   # SC4-05
        if _COMPONENTS_AVAILABLE:
            render_session_log(log)
        else:
            if not log:
                st.info("No inferences logged yet.")
            else:
                log_df = pd.DataFrame(log)
                st.dataframe(log_df, use_container_width=True)
                csv = log_df.to_csv(index=False).encode("utf-8")
                st.download_button("📥 Export Log to CSV", data=csv,
                                   file_name="session_log.csv", mime="text/csv")

        if st.button("🗑️ Clear Log"):
            st.session_state.inference_log = []
            st.rerun()
