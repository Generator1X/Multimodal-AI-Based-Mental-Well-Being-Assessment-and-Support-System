"""Assessment step helpers for Streamlit UI."""

from __future__ import annotations

import streamlit as st

from src.conversation.engine import CONVERSATION_PROMPTS, generate_empathetic_response, get_prompt
from src.crisis.detector import detect_crisis, render_crisis_hotline_md
from src.nlp.analyze import analyze_text


def render_crisis_banner(crisis: dict) -> None:
    if not crisis.get("is_crisis"):
        return
    st.error("**Crisis Alert** — Immediate support is recommended.")
    for reason in crisis.get("reasons", []):
        st.warning(reason)
    st.markdown(render_crisis_hotline_md())


def render_conversation_step(step_index: int, conv_step: int) -> None:
    """Render one guided conversation turn (conv_step 0..4 maps to prompts)."""
    prompt = get_prompt(conv_step)
    if not prompt:
        st.warning("Conversation complete.")
        return

    st.markdown(f'<div class="step-box">Guided conversation {conv_step + 1} of {len(CONVERSATION_PROMPTS)}</div>', unsafe_allow_html=True)
    st.markdown(f"**Talk2Mind:** {prompt.question}")
    st.caption(prompt.follow_up_hint)

    text_key = f"conv_text_{conv_step}"
    user_text = st.text_area(
        "Your response",
        placeholder=prompt.placeholder,
        height=120,
        key=text_key,
    )

    if user_text.strip():
        analysis = analyze_text(user_text)
        reply = generate_empathetic_response(user_text, prompt)

        if analysis.crisis_keywords:
            st.error("We detected language that may indicate you need immediate support. Please see crisis resources below.")
            st.markdown(render_crisis_hotline_md())

        st.info(f"**Talk2Mind:** {reply}")

        col1, col2, col3 = st.columns(3)
        col1.metric("Sentiment", f"{analysis.sentiment_score:+.2f}")
        col2.metric("Distress", f"{analysis.distress_score:.0f}/100")
        col3.metric("Words", analysis.word_count)

        log: list = st.session_state.get("conversation_log", [])
        entry = {"prompt_id": prompt.prompt_id, "question": prompt.question, "answer": user_text, "reply": reply}
        if not any(e.get("prompt_id") == prompt.prompt_id for e in log):
            log.append(entry)
        else:
            log = [entry if e.get("prompt_id") == prompt.prompt_id else e for e in log]
        st.session_state.conversation_log = log

        texts: list = st.session_state.get("text_responses", [])
        while len(texts) <= conv_step:
            texts.append("")
        texts[conv_step] = user_text
        st.session_state.text_responses = texts

        analyses = st.session_state.get("nlp_analyses", [])
        while len(analyses) <= conv_step:
            analyses.append(None)
        analyses[conv_step] = analysis.to_dict()
        st.session_state.nlp_analyses = analyses
