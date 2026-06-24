"""Mental well-being scoring and risk indicators."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from src.fusion.extract_features import build_feature_vector
from src.questionnaire import QuestionnaireScores
from src.utils import FEATURE_NAMES, FUSION_MODEL_PATH


def load_fusion_model(path: Path | None = None) -> dict | None:
    p = path or FUSION_MODEL_PATH
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def compute_indicators(
    fer_summary: dict[str, float],
    ser_summary: dict[str, float],
    questionnaire: QuestionnaireScores | dict,
    nlp_summary: dict | None = None,
    crisis: dict | None = None,
) -> dict[str, bool]:
    if isinstance(questionnaire, QuestionnaireScores):
        q = questionnaire.to_dict()
    else:
        q = questionnaire

    nlp = nlp_summary or {}
    crisis = crisis or {}

    return {
        "stress": q.get("dass_str", 0) > 14 or ser_summary.get("angry", 0) > 0.35 or nlp.get("stress_cue", 0) > 0.4,
        "anxiety": q.get("gad7_raw", 0) > 10 or fer_summary.get("fear", 0) > 0.3 or nlp.get("anxiety_cue", 0) > 0.4,
        "emotional_fatigue": q.get("phq9_raw", 0) > 10 and (fer_summary.get("sad", 0) > 0.25 or nlp.get("sentiment_score", 0) < -0.3),
        "crisis": crisis.get("is_crisis", False),
    }


def rule_based_wellbeing_score(
    fer_summary: dict[str, float],
    ser_summary: dict[str, float],
    questionnaire: QuestionnaireScores | dict,
    self_report_mood: float = 5.0,
    sleep_quality: float = 5.0,
    nlp_summary: dict | None = None,
) -> float:
    """Fallback scoring when fusion model is unavailable."""
    if isinstance(questionnaire, QuestionnaireScores):
        q = questionnaire.to_dict()
    else:
        q = questionnaire

    nlp = nlp_summary or {}

    negative_emo = (
        fer_summary.get("sad", 0) + fer_summary.get("fear", 0) + fer_summary.get("angry", 0)
        + ser_summary.get("sad", 0) + ser_summary.get("fearful", 0) + ser_summary.get("angry", 0)
    ) / 6.0

    positive_emo = (
        fer_summary.get("happy", 0) + fer_summary.get("neutral", 0)
        + ser_summary.get("happy", 0) + ser_summary.get("calm", 0)
    ) / 4.0

    symptom_burden = (
        q.get("phq9_norm", 0) * 0.3
        + q.get("gad7_norm", 0) * 0.3
        + min(100, q.get("dass_str", 0) * 2.5) * 0.2
        + nlp.get("distress_score", 0) * 0.2
    ) / 100.0

    mood_factor = (self_report_mood / 10.0 + sleep_quality / 10.0) / 2.0
    nlp_factor = (nlp.get("sentiment_score", 0) + 1) / 2

    score = 100.0 * (
        0.2 * mood_factor
        + 0.2 * positive_emo
        + 0.2 * (1.0 - negative_emo)
        + 0.2 * (1.0 - symptom_burden)
        + 0.2 * nlp_factor
    )
    return float(np.clip(score, 0, 100))


def compute_wellbeing_score(
    fer_summary: dict[str, float],
    ser_summary: dict[str, float],
    questionnaire: QuestionnaireScores | dict,
    self_report_mood: float = 5.0,
    sleep_quality: float = 5.0,
    session_duration_min: float = 10.0,
    nlp_summary: dict | None = None,
    crisis: dict | None = None,
    model_bundle: dict | None = None,
) -> tuple[float, dict[str, bool], np.ndarray]:
    """Return wellbeing score, indicators, and feature vector."""
    bundle = model_bundle or load_fusion_model()
    features = build_feature_vector(
        fer_summary, ser_summary, questionnaire,
        self_report_mood, sleep_quality, session_duration_min,
        nlp_summary=nlp_summary,
    )

    score = rule_based_wellbeing_score(
        fer_summary, ser_summary, questionnaire,
        self_report_mood, sleep_quality, nlp_summary,
    )

    if bundle is not None:
        try:
            model = bundle["model"]
            expected = getattr(model, "n_features_in_", len(FEATURE_NAMES))
            if features.shape[0] == expected:
                score = float(np.clip(model.predict(features.reshape(1, -1))[0], 0, 100))
        except Exception:
            pass

    indicators = compute_indicators(fer_summary, ser_summary, questionnaire, nlp_summary, crisis)
    return score, indicators, features
