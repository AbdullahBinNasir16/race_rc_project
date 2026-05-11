"""
quiz_card.py
============
Reusable Streamlit component for the Quiz View (Screen 2).
Renders question, options, check button, and result display.
"""

import streamlit as st


OPTION_LABELS = ["A", "B", "C", "D"]


def render_passage_excerpt(article: str, max_chars: int = 600):
    """Display a truncated passage excerpt."""
    excerpt = article[:max_chars] + ("…" if len(article) > max_chars else "")
    st.subheader("📖 Passage (excerpt)")
    st.markdown(f"> {excerpt}")
    st.divider()


def render_question_block(question: str):
    """Display the question text prominently (SC2-01)."""
    st.subheader("❓ Question")
    st.markdown(f"**{question}**")


def render_options(options: list, current_selection: int = 0) -> int:
    """
    Render four answer options as radio buttons (SC2-02, SC2-03).

    Returns the index of the currently selected option.
    """
    if len(options) < 4:
        options = (options + ["Option"] * 4)[:4]

    st.subheader("Choose your answer:")
    user_answer = st.radio(
        "Options",
        [f"{OPTION_LABELS[i]}. {options[i]}" for i in range(4)],
        index=current_selection if current_selection is not None else 0,
        label_visibility="collapsed",
    )
    return OPTION_LABELS.index(user_answer[0])


def render_result(
    is_correct: bool,
    selected_idx: int,
    correct_idx: int,
    options: list,
    explanation: str = "",
):
    """
    Render colour-coded result feedback (SC2-05, SC2-06).
    GREEN for correct, RED for incorrect.
    """
    if correct_idx is None:
        return

    if is_correct:
        st.success(
            f"✅ Correct! The answer is **{OPTION_LABELS[correct_idx]}. {options[correct_idx]}**"
        )
    else:
        st.error(
            f"❌ Incorrect. You selected **{OPTION_LABELS[selected_idx]}**. "
            f"The correct answer is **{OPTION_LABELS[correct_idx]}. {options[correct_idx]}**"
        )

    if explanation:
        st.info(f"💬 **Explanation:** {explanation}")

    # SC4-07 — label AI-generated content
    st.caption("⚠️ This answer verification is AI-generated and may contain errors.")


def render_action_buttons():
    """
    Render 'Check Answer' and 'Get a Hint' side-by-side.
    Returns (check_clicked, hint_clicked).
    """
    col1, col2 = st.columns(2)
    with col1:
        check = st.button("✅ Check Answer", use_container_width=True, type="primary")
    with col2:
        hint = st.button("💡 Get a Hint", use_container_width=True)
    return check, hint
