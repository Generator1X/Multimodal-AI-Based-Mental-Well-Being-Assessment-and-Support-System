"""Talk2Mind Streamlit application — multimodal mental well-being assessment."""

from __future__ import annotations

import sys
import time
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.database import export_sessions_csv, get_progress_data, get_session, list_sessions, save_session  # noqa: E402
from src.facial.infer import aggregate_predictions, predict_frame, predict_image_bytes  # noqa: E402
from src.fusion.score import compute_wellbeing_score  # noqa: E402
from src.questionnaire import (  # noqa: E402
    DASS21_QUESTIONS,
    DASS_LIKERT_LABELS,
    GAD7_QUESTIONS,
    LIKERT_LABELS,
    PHQ9_QUESTIONS,
    compute_all_scores,
)
from src.recommendations import get_recommendations  # noqa: E402
from src.speech.infer import aggregate_predictions as ser_aggregate  # noqa: E402
from src.speech.infer import predict_audio  # noqa: E402
from app.components.assessment_ui import render_conversation_step, render_crisis_banner  # noqa: E402
from src.utils import DISCLAIMER, FER_EMOTIONS, METADATA_PATH, SER_EMOTIONS, ensure_directories, load_json  # noqa: E402
from src.conversation.engine import CONVERSATION_PROMPTS  # noqa: E402
from src.crisis.detector import detect_crisis, render_crisis_hotline_md  # noqa: E402
from src.nlp.analyze import aggregate_text_analyses, analyze_text  # noqa: E402

ensure_directories()

st.set_page_config(
    page_title="Talk2Mind",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-title { font-size: 2.4rem; font-weight: 700; color: #1E40AF; }
    .subtitle { color: #64748B; margin-bottom: 1.5rem; }
    .disclaimer { background: #FEF3C7; padding: 1rem; border-radius: 8px; border-left: 4px solid #F59E0B; color: #1E293B; }
    .score-high { color: #059669; font-size: 2rem; font-weight: 700; }
    .score-mid { color: #D97706; font-size: 2rem; font-weight: 700; }
    .score-low { color: #DC2626; font-size: 2rem; font-weight: 700; }
    .step-box { background: #F0F9FF; padding: 1rem; border-radius: 10px; margin: 0.5rem 0; border: 1px solid #BAE6FD; }
    .question-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .question-text { font-size: 1rem; font-weight: 600; color: #1E293B; margin-bottom: 0.5rem; }
    .scale-hint { font-size: 0.85rem; color: #64748B; margin-bottom: 1rem; }
    .crisis-banner { background: #FEE2E2; border: 2px solid #DC2626; padding: 1rem; border-radius: 8px; margin: 1rem 0; }
    .chat-bubble { background: #EFF6FF; padding: 0.75rem 1rem; border-radius: 12px; margin: 0.5rem 0; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def init_session_state():
    defaults = {
        "nav_page": "Home",
        "assessment_step": 0,
        "session_start": None,
        "consent": False,
        "self_report_mood": 5,
        "sleep_quality": 5,
        "phq9_responses": [0] * 9,
        "gad7_responses": [0] * 7,
        "dass21_responses": [0] * 21,
        "fer_predictions": [],
        "ser_predictions": [],
        "text_responses": [],
        "nlp_analyses": [],
        "conversation_log": [],
        "last_results": None,
        "last_session_id": None,
        "user_alias": "anonymous",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_likert(question: str, key: str, index: int, labels: dict | None = None) -> int:
    labels = labels or LIKERT_LABELS
    with st.container(border=True):
        st.markdown(f"**{index + 1}. {question}**")
        choice = st.radio(
            "Select one option",
            options=[0, 1, 2, 3],
            format_func=lambda x: labels[x],
            key=key,
            horizontal=True,
            label_visibility="collapsed",
        )
    return choice


def render_scale_hint(labels: dict | None = None) -> None:
    labels = labels or LIKERT_LABELS
    hint = " | ".join(f"**{k}** = {v}" for k, v in labels.items())
    st.markdown(f'<p class="scale-hint">{hint}</p>', unsafe_allow_html=True)


def render_question_batch(
    questions: list[str],
    key_prefix: str,
    responses_key: str,
    batch_start: int,
    batch_size: int,
    labels: dict | None = None,
) -> list[int]:
    """Render a paginated slice of questions and return full response list."""
    stored: list[int] = list(st.session_state.get(responses_key, [0] * len(questions)))
    end = min(batch_start + batch_size, len(questions))
    for i in range(batch_start, end):
        stored[i] = render_likert(questions[i], f"{key_prefix}_{i}", i, labels)
    st.session_state[responses_key] = stored
    return stored


def score_class(score: float) -> str:
    if score >= 70:
        return "score-high"
    if score >= 45:
        return "score-mid"
    return "score-low"


def page_home():
    st.markdown('<p class="main-title">Talk2Mind</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Multimodal AI-Based Mental Well-Being Assessment</p>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        Talk2Mind analyzes your emotional state through:
        - **Facial expression** analysis (webcam / computer vision)
        - **Speech emotion** analysis (microphone / voice features)
        - **Validated questionnaires** (PHQ-9, GAD-7, DASS-21)
        - **AI-guided conversation** with NLP text analysis
        - **Crisis detection** and personalized recommendations

        A guided session takes approximately **10–15 minutes**.
        """)
        st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)

        if st.button("Start New Assessment", type="primary", use_container_width=True):
            st.session_state.nav_page = "Assessment"
            st.session_state.assessment_step = 1
            st.session_state.session_start = time.time()
            st.session_state.fer_predictions = []
            st.session_state.ser_predictions = []
            st.session_state.text_responses = []
            st.session_state.nlp_analyses = []
            st.session_state.conversation_log = []
            st.session_state.last_results = None
            st.rerun()

    with col2:
        sessions = list_sessions(5)
        st.subheader("Recent Sessions")
        if sessions:
            for s in sessions[:5]:
                st.caption(f"{s['created_at'][:10]} — Score: {s['wellbeing_score']:.0f}")
        else:
            st.info("No sessions yet. Start your first assessment!")


def page_assessment():
    init_session_state()
    step = st.session_state.assessment_step
    total_steps = 15
    conv_start = 6
    conv_end = conv_start + len(CONVERSATION_PROMPTS) - 1  # steps 6-10
    voice1_step = conv_end + 1
    voice2_step = conv_end + 2
    face_step = conv_end + 3
    review_step = conv_end + 4
    results_step = conv_end + 5

    if step == 0:
        st.info("Go to **Home** and click **Start New Assessment**, or use the button below.")
        if st.button("Begin Assessment Here", type="primary"):
            st.session_state.assessment_step = 1
            st.session_state.session_start = time.time()
            st.session_state.fer_predictions = []
            st.session_state.ser_predictions = []
            st.session_state.text_responses = []
            st.session_state.nlp_analyses = []
            st.session_state.conversation_log = []
            st.session_state.last_results = None
            st.rerun()
        return

    step_labels = {
        1: "Consent", 2: "Mood", 3: "PHQ-9", 4: "GAD-7", 5: "DASS-21",
        **{i: f"Conversation {i - conv_start + 1}" for i in range(conv_start, conv_end + 1)},
        voice1_step: "Voice 1", voice2_step: "Voice 2", face_step: "Facial",
        review_step: "Review", results_step: "Results",
    }
    st.progress(step / total_steps, text=f"Step {step}/{total_steps}: {step_labels.get(step, '')}")

    nav_cols = st.columns([1, 1, 6])
    with nav_cols[0]:
        if step > 1 and st.button("Back"):
            st.session_state.assessment_step = step - 1
            st.rerun()
    with nav_cols[1]:
        if st.button("Restart"):
            st.session_state.assessment_step = 1
            st.session_state.phq9_responses = [0] * 9
            st.session_state.gad7_responses = [0] * 7
            st.session_state.dass21_responses = [0] * 21
            st.session_state.text_responses = []
            st.session_state.conversation_log = []
            st.rerun()

    if step == 1:
        st.subheader("Welcome & Consent")
        st.markdown("Before we begin, please read and accept the following:")
        st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
        consent = st.checkbox("I understand this is a wellness tool, not a medical diagnosis.")
        if st.button("Continue", disabled=not consent):
            st.session_state.consent = True
            st.session_state.assessment_step = 2
            st.rerun()

    elif step == 2:
        st.subheader("Baseline Self-Report")
        st.session_state.self_report_mood = st.slider(
            "How would you rate your overall mood today? (1 = very low, 10 = excellent)",
            1, 10, st.session_state.self_report_mood,
        )
        st.session_state.sleep_quality = st.slider(
            "How was your sleep last night? (1 = very poor, 10 = excellent)",
            1, 10, st.session_state.sleep_quality,
        )
        if st.button("Continue"):
            st.session_state.assessment_step = 3
            st.rerun()

    elif step == 3:
        st.subheader("PHQ-9 — Depression Screening")
        st.caption("Over the last 2 weeks, how often have you been bothered by each item?")
        render_scale_hint()
        st.markdown('<div class="step-box">Answer all 9 questions below, then click Continue.</div>', unsafe_allow_html=True)
        responses = render_question_batch(PHQ9_QUESTIONS, "phq9", "phq9_responses", 0, 9)
        if st.button("Continue", type="primary"):
            st.session_state.phq9_responses = responses
            st.session_state.assessment_step = 4
            st.rerun()

    elif step == 4:
        st.subheader("GAD-7 — Anxiety Screening")
        st.caption("Over the last 2 weeks, how often have you been bothered by each item?")
        render_scale_hint()
        st.markdown('<div class="step-box">Answer all 7 questions below, then click Continue.</div>', unsafe_allow_html=True)
        responses = render_question_batch(GAD7_QUESTIONS, "gad7", "gad7_responses", 0, 7)
        if st.button("Continue", type="primary"):
            st.session_state.gad7_responses = responses
            st.session_state.assessment_step = 5
            st.rerun()

    elif step == 5:
        st.subheader("DASS-21 — Depression, Anxiety & Stress")
        st.caption("Please read each statement and select how much it applied to you over the past week.")
        render_scale_hint(DASS_LIKERT_LABELS)
        st.markdown('<div class="step-box">Answer all 21 questions below, then click Continue.</div>', unsafe_allow_html=True)

        st.markdown("#### Depression items")
        responses = render_question_batch(DASS21_QUESTIONS, "dass", "dass21_responses", 0, 7, DASS_LIKERT_LABELS)
        st.markdown("#### Anxiety items")
        responses = render_question_batch(DASS21_QUESTIONS, "dass", "dass21_responses", 7, 7, DASS_LIKERT_LABELS)
        st.markdown("#### Stress items")
        responses = render_question_batch(DASS21_QUESTIONS, "dass", "dass21_responses", 14, 7, DASS_LIKERT_LABELS)

        if st.button("Continue", type="primary"):
            st.session_state.dass21_responses = responses
            st.session_state.assessment_step = 6
            st.rerun()

    elif conv_start <= step <= conv_end:
        conv_idx = step - conv_start
        st.subheader(f"AI-Guided Conversation ({conv_idx + 1}/{len(CONVERSATION_PROMPTS)})")
        render_conversation_step(step, conv_idx)
        if st.button("Continue", type="primary"):
            st.session_state.assessment_step = step + 1
            st.rerun()

    elif step == voice1_step:
        st.subheader("Voice Prompt 1")
        st.markdown("**Please record a short response (30–60 seconds):**")
        st.markdown("*How did you sleep last night? Describe your rest and how you felt this morning.*")
        audio = st.audio_input("Record your response", key="audio1")
        if audio is not None:
            pred = predict_audio(audio.read())
            st.session_state.ser_predictions.append(pred)
            st.json({k: round(v, 3) for k, v in pred.items()})
        if st.button("Continue"):
            st.session_state.assessment_step = voice2_step
            st.rerun()

    elif step == voice2_step:
        st.subheader("Voice Prompt 2")
        st.markdown("**Please record a short response:**")
        st.markdown("*What has been stressing you lately? Share anything on your mind.*")
        audio = st.audio_input("Record your response", key="audio2")
        if audio is not None:
            pred = predict_audio(audio.read())
            st.session_state.ser_predictions.append(pred)
            st.json({k: round(v, 3) for k, v in pred.items()})
        if st.button("Continue"):
            st.session_state.assessment_step = face_step
            st.rerun()

    elif step == face_step:
        st.subheader("Facial Expression Capture")
        st.markdown("Allow camera access or upload a photo while reflecting on how you feel right now.")
        cam = st.camera_input("Take a photo")
        upload = st.file_uploader("Or upload an image", type=["jpg", "jpeg", "png"])
        if cam is not None:
            pred = predict_image_bytes(cam.getvalue())
            st.session_state.fer_predictions.append(pred)
            st.success("Face analyzed.")
        elif upload is not None:
            pred = predict_image_bytes(upload.read())
            st.session_state.fer_predictions.append(pred)
            st.success("Image analyzed.")
        if st.button("Continue"):
            st.session_state.assessment_step = review_step
            st.rerun()

    elif step == review_step:
        st.subheader("Review & Compute Score")
        q_scores = compute_all_scores(
            st.session_state.phq9_responses,
            st.session_state.gad7_responses,
            st.session_state.dass21_responses,
        )
        fer_summary = aggregate_predictions(st.session_state.fer_predictions) if st.session_state.fer_predictions else {e: 1/7 for e in FER_EMOTIONS}
        ser_summary = ser_aggregate(st.session_state.ser_predictions) if st.session_state.ser_predictions else {e: 1/8 for e in SER_EMOTIONS}

        from src.nlp.analyze import TextAnalysis
        analyses = []
        for a in st.session_state.nlp_analyses:
            if a:
                analyses.append(TextAnalysis(
                    sentiment_score=a.get("sentiment_score", 0),
                    distress_score=a.get("distress_score", 0),
                    anxiety_cue=a.get("anxiety_cue", 0),
                    stress_cue=a.get("stress_cue", 0),
                    sleep_cue=a.get("sleep_cue", 0),
                    word_count=a.get("word_count", 0),
                    crisis_keywords=a.get("crisis_keywords", []),
                    topics=a.get("topics", []),
                ))
        nlp_summary = aggregate_text_analyses(analyses)

        crisis = detect_crisis(
            phq9_responses=st.session_state.phq9_responses,
            text_responses=st.session_state.text_responses,
            nlp_summary=nlp_summary,
        ).to_dict()
        render_crisis_banner(crisis)

        duration = (time.time() - st.session_state.session_start) / 60.0 if st.session_state.session_start else 10.0

        score, indicators, features = compute_wellbeing_score(
            fer_summary, ser_summary, q_scores,
            st.session_state.self_report_mood,
            st.session_state.sleep_quality,
            duration,
            nlp_summary=nlp_summary,
            crisis=crisis,
        )
        recs = get_recommendations(score, indicators, q_scores.to_dict(), crisis, nlp_summary)

        results = {
            "wellbeing_score": score,
            "indicators": indicators,
            "fer_summary": fer_summary,
            "ser_summary": ser_summary,
            "nlp_summary": nlp_summary,
            "crisis": crisis,
            "conversation_log": st.session_state.conversation_log,
            "questionnaire": q_scores.to_dict(),
            "recommendations": recs,
            "duration_min": duration,
            "feature_vector": features.tolist(),
        }
        st.session_state.last_results = results

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("PHQ-9", q_scores.phq9_raw, q_scores.phq9_severity)
        col2.metric("GAD-7", q_scores.gad7_raw, q_scores.gad7_severity)
        col3.metric("NLP Distress", f"{nlp_summary.get('distress_score', 0):.0f}")
        col4.metric("Crisis Level", crisis.get("level", "none").upper())

        st.markdown(f'<p class="{score_class(score)}">Well-Being Score: {score:.1f} / 100</p>', unsafe_allow_html=True)

        if st.button("Save & View Recommendations", type="primary"):
            sid = save_session(
                wellbeing_score=score,
                phq9_score=q_scores.phq9_raw,
                gad7_score=q_scores.gad7_raw,
                dass_scores={"dep": q_scores.dass_dep, "anx": q_scores.dass_anx, "str": q_scores.dass_str},
                fer_summary=fer_summary,
                ser_summary=ser_summary,
                nlp_summary=nlp_summary,
                conversation_log=st.session_state.conversation_log,
                indicators=indicators,
                recommendations=recs,
                feature_vector=features.tolist(),
                duration_min=duration,
                self_report_mood=st.session_state.self_report_mood,
                sleep_quality=st.session_state.sleep_quality,
                crisis_flag=crisis.get("is_crisis", False),
                crisis_level=crisis.get("level", "none"),
                user_alias=st.session_state.user_alias,
            )
            st.session_state.last_session_id = sid
            st.session_state.assessment_step = results_step
            st.rerun()

    elif step == results_step:
        st.subheader("Your Personalized Recommendations")
        results = st.session_state.last_results
        if not results:
            st.warning("No results found.")
            return

        score = results["wellbeing_score"]
        st.markdown(f'<p class="{score_class(score)}">Well-Being Score: {score:.1f} / 100</p>', unsafe_allow_html=True)

        ind = results["indicators"]
        crisis = results.get("crisis", {})
        if crisis.get("is_crisis"):
            render_crisis_banner(crisis)

        cols = st.columns(4)
        cols[0].metric("Stress", "Yes" if ind.get("stress") else "No")
        cols[1].metric("Anxiety", "Yes" if ind.get("anxiety") else "No")
        cols[2].metric("Fatigue", "Yes" if ind.get("emotional_fatigue") else "No")
        cols[3].metric("Crisis", crisis.get("level", "none").upper())

        nlp = results.get("nlp_summary", {})
        if nlp:
            st.subheader("NLP Conversation Insights")
            c1, c2, c3 = st.columns(3)
            c1.metric("Sentiment", f"{nlp.get('sentiment_score', 0):+.2f}")
            c2.metric("Distress", f"{nlp.get('distress_score', 0):.0f}")
            c3.metric("Topics", ", ".join(nlp.get("topics", [])) or "—")

        for rec in results["recommendations"]:
            if rec["category"] == "crisis":
                st.error(f"**{rec['title']}** — {rec['description']}")
            elif rec["category"] == "disclaimer":
                st.warning(rec["description"])
            else:
                with st.expander(f"[{rec['category'].upper()}] {rec['title']}", expanded=rec["priority"] == 1):
                    st.write(rec["description"])

        if st.button("Start New Assessment"):
            st.session_state.assessment_step = 0
            st.rerun()


def page_results():
    st.subheader("Session Results")
    sessions = list_sessions(20)
    if not sessions:
        st.info("Complete an assessment to see results.")
        return

    options = {f"{s['created_at'][:19]} — Score {s['wellbeing_score']:.0f}": s["id"] for s in sessions}
    selected = st.selectbox("Select session", list(options.keys()))
    session = get_session(options[selected])
    if not session:
        return

    score = session["wellbeing_score"]
    st.markdown(f'<p class="{score_class(score)}">Well-Being Score: {score:.1f}</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        fer = session.get("fer_summary", {})
        if fer:
            fig = px.bar(x=list(fer.keys()), y=list(fer.values()), title="Facial Emotions")
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        ser = session.get("ser_summary", {})
        if ser:
            fig = px.bar(x=list(ser.keys()), y=list(ser.values()), title="Speech Emotions")
            st.plotly_chart(fig, use_container_width=True)

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#3B82F6"},
            "steps": [
                {"range": [0, 45], "color": "#FECACA"},
                {"range": [45, 70], "color": "#FDE68A"},
                {"range": [70, 100], "color": "#BBF7D0"},
            ],
        },
        title={"text": "Mental Well-Being Score"},
    ))
    st.plotly_chart(fig, use_container_width=True)


def page_progress():
    st.subheader("Progress Over Time")
    data = get_progress_data()
    if len(data) < 1:
        st.info("Complete at least one assessment to track progress.")
        return

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])

    fig = px.line(df, x="date", y="wellbeing_score", markers=True, title="Well-Being Score Trend")
    fig.update_layout(yaxis_range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

    if len(df) >= 2:
        change = df["wellbeing_score"].iloc[-1] - df["wellbeing_score"].iloc[0]
        st.metric("Overall Change", f"{change:+.1f} points")

    fig2 = px.line(df, x="date", y=["phq9", "gad7"], markers=True, title="PHQ-9 & GAD-7 Raw Scores")
    st.plotly_chart(fig2, use_container_width=True)

    if st.button("Export session history to CSV"):
        path = export_sessions_csv()
        st.success(f"Exported to `{path}`")
        try:
            with open(path, encoding="utf-8") as f:
                st.download_button("Download CSV", f.read(), file_name="talk2mind_sessions.csv", mime="text/csv")
        except FileNotFoundError:
            st.info("No sessions to export yet.")


def page_about():
    st.subheader("About Talk2Mind")
    st.markdown("""
    **Talk2Mind** is a multimodal AI mental well-being system:
    - Facial Emotion Recognition (OpenCV + TensorFlow CNN)
    - Speech Emotion Recognition (librosa + sklearn)
    - PHQ-9, GAD-7, DASS-21 questionnaires
    - AI-guided conversation with NLP text analysis
    - Crisis detection and multimodal fusion (XGBoost)
    - FastAPI backend (`backend/api/main.py`)
    """)

    if st.button("Run Full Evaluation", help="Regenerates PDF reports in reports/"):
        with st.spinner("Running evaluation..."):
            import subprocess
            subprocess.run([sys.executable, "-m", "src.evaluate"], cwd=str(ROOT), check=False)
            subprocess.run([sys.executable, "scripts/generate_documentation.py"], cwd=str(ROOT), check=False)
        st.success("Reports updated in `reports/` folder.")

    metadata = load_json(METADATA_PATH)
    if metadata:
        st.json(metadata)
    else:
        st.info("Train models with `python -m src.facial.train` etc. to see metrics here.")

    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


def main():
    init_session_state()

    st.sidebar.title("Talk2Mind")
    pages = ["Home", "Assessment", "Results", "Progress", "About"]
    default_index = pages.index(st.session_state.nav_page) if st.session_state.nav_page in pages else 0
    page = st.sidebar.radio("Navigation", pages, index=default_index)
    st.session_state.nav_page = page

    if page == "Home":
        page_home()
    elif page == "Assessment":
        page_assessment()
    elif page == "Results":
        page_results()
    elif page == "Progress":
        page_progress()
    elif page == "About":
        page_about()


if __name__ == "__main__":
    main()
