"""FastAPI backend for Talk2Mind (optional API layer)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.config import APP_NAME  # noqa: E402
from src.conversation.engine import generate_empathetic_response, get_prompt  # noqa: E402
from src.crisis.detector import detect_crisis  # noqa: E402
from src.database import get_progress_data, get_session, list_sessions, save_session  # noqa: E402
from src.fusion.score import compute_wellbeing_score  # noqa: E402
from src.nlp.analyze import aggregate_text_analyses, analyze_text  # noqa: E402
from src.questionnaire import compute_all_scores  # noqa: E402
from src.recommendations import get_recommendations  # noqa: E402

app = FastAPI(title=APP_NAME, version="2.0.0", description="Talk2Mind Multimodal Well-Being API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextAnalyzeRequest(BaseModel):
    text: str


class ConversationRequest(BaseModel):
    prompt_index: int = 0
    user_text: str


class ScoreRequest(BaseModel):
    phq9: list[int] = Field(default_factory=lambda: [0] * 9)
    gad7: list[int] = Field(default_factory=lambda: [0] * 7)
    dass21: list[int] = Field(default_factory=lambda: [0] * 21)
    fer_summary: dict = Field(default_factory=dict)
    ser_summary: dict = Field(default_factory=dict)
    text_responses: list[str] = Field(default_factory=list)
    self_report_mood: float = 5.0
    sleep_quality: float = 5.0
    duration_min: float = 10.0


@app.get("/api/health")
def health():
    return {"status": "ok", "app": APP_NAME}


@app.post("/api/nlp/analyze")
def nlp_analyze(req: TextAnalyzeRequest):
    result = analyze_text(req.text)
    return result.to_dict()


@app.post("/api/conversation/respond")
def conversation_respond(req: ConversationRequest):
    prompt = get_prompt(req.prompt_index)
    if not prompt:
        raise HTTPException(404, "Prompt not found")
    reply = generate_empathetic_response(req.user_text, prompt)
    analysis = analyze_text(req.user_text)
    return {"reply": reply, "nlp": analysis.to_dict(), "prompt_id": prompt.prompt_id}


@app.post("/api/session/score")
def score_session(req: ScoreRequest):
    q_scores = compute_all_scores(req.phq9, req.gad7, req.dass21)
    analyses = [analyze_text(t) for t in req.text_responses if t.strip()]
    nlp_summary = aggregate_text_analyses(analyses)

    fer = req.fer_summary or {e: 1 / 7 for e in ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]}
    ser = req.ser_summary or {e: 1 / 8 for e in ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]}

    crisis = detect_crisis(
        phq9_responses=req.phq9,
        text_responses=req.text_responses,
        nlp_summary=nlp_summary,
    ).to_dict()

    score, indicators, features = compute_wellbeing_score(
        fer, ser, q_scores,
        req.self_report_mood, req.sleep_quality, req.duration_min,
        nlp_summary=nlp_summary, crisis=crisis,
    )
    recs = get_recommendations(score, indicators, q_scores.to_dict(), crisis, nlp_summary)

    return {
        "wellbeing_score": score,
        "indicators": indicators,
        "nlp_summary": nlp_summary,
        "crisis": crisis,
        "recommendations": recs,
        "questionnaire": q_scores.to_dict(),
        "feature_vector": features.tolist(),
    }


@app.get("/api/sessions")
def api_list_sessions(limit: int = 20):
    return list_sessions(limit)


@app.get("/api/sessions/{session_id}")
def api_get_session(session_id: str):
    session = get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    return session


@app.get("/api/progress")
def api_progress():
    return get_progress_data()
