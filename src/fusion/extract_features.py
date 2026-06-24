"""Combine modality outputs into a single feature vector."""

from __future__ import annotations

import numpy as np

from src.questionnaire import QuestionnaireScores
from src.utils import FEATURE_NAMES, FER_EMOTIONS, SER_EMOTIONS


def fer_dict_to_vector(fer: dict[str, float]) -> list[float]:
    return [float(fer.get(e, 0.0)) for e in FER_EMOTIONS]


def ser_dict_to_vector(ser: dict[str, float]) -> list[float]:
    return [float(ser.get(e, 0.0)) for e in SER_EMOTIONS]


def nlp_dict_to_vector(nlp: dict | None) -> list[float]:
    nlp = nlp or {}
    sentiment = float(nlp.get("sentiment_score", 0))
    sentiment_norm = (sentiment + 1) / 2 * 100  # map -1..1 to 0..100
    return [
        sentiment_norm,
        float(nlp.get("distress_score", 0)),
        float(nlp.get("anxiety_cue", 0)) * 100,
        float(nlp.get("stress_cue", 0)) * 100,
        float(nlp.get("sleep_cue", 0)) * 100,
    ]


def build_feature_vector(
    fer_summary: dict[str, float],
    ser_summary: dict[str, float],
    questionnaire: QuestionnaireScores | dict,
    self_report_mood: float = 5.0,
    sleep_quality: float = 5.0,
    session_duration_min: float = 10.0,
    nlp_summary: dict | None = None,
) -> np.ndarray:
    """Build the multimodal feature vector (face + speech + questionnaire + NLP)."""
    if isinstance(questionnaire, QuestionnaireScores):
        q = questionnaire.to_dict()
    else:
        q = questionnaire

    mood_norm = (float(self_report_mood) / 10.0) * 100
    sleep_norm = (float(sleep_quality) / 10.0) * 100

    parts = (
        fer_dict_to_vector(fer_summary)
        + ser_dict_to_vector(ser_summary)
        + [
            float(q.get("phq9_norm", 0)),
            float(q.get("gad7_norm", 0)),
            float(q.get("dass_dep", 0)),
            float(q.get("dass_anx", 0)),
            float(q.get("dass_str", 0)),
            mood_norm,
            sleep_norm,
            float(session_duration_min),
        ]
        + nlp_dict_to_vector(nlp_summary)
    )
    assert len(parts) == len(FEATURE_NAMES), f"Expected {len(FEATURE_NAMES)} features, got {len(parts)}"
    return np.array(parts, dtype=np.float32)


def vector_to_dict(vector: np.ndarray) -> dict[str, float]:
    return {name: float(vector[i]) for i, name in enumerate(FEATURE_NAMES)}
