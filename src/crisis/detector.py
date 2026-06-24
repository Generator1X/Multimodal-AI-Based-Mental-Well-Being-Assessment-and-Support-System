"""Crisis detection from questionnaires, NLP, and session signals."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import CRISIS_HOTLINE, CRISIS_HOTLINE_LABEL, CRISIS_TEXT_LINE
from src.nlp.analyze import TextAnalysis, analyze_text


@dataclass
class CrisisAssessment:
    is_crisis: bool
    level: str  # none | watch | elevated | critical
    reasons: list[str]
    actions: list[str]

    def to_dict(self) -> dict:
        return {
            "is_crisis": self.is_crisis,
            "level": self.level,
            "reasons": self.reasons,
            "actions": self.actions,
        }


def detect_crisis(
    phq9_responses: list[int] | None = None,
    text_responses: list[str] | None = None,
    nlp_summary: dict | None = None,
    wellbeing_score: float | None = None,
) -> CrisisAssessment:
    """Evaluate crisis level from all available session signals."""
    reasons: list[str] = []
    level = "none"

    phq9 = phq9_responses or []
    if len(phq9) >= 9 and phq9[8] >= 1:
        reasons.append("PHQ-9 item 9: thoughts of self-harm reported")
        level = "critical"

    texts = text_responses or []
    for text in texts:
        analysis = analyze_text(text)
        if analysis.crisis_keywords:
            reasons.append(f"Crisis language detected: {', '.join(analysis.crisis_keywords[:3])}")
            level = "critical"

    nlp = nlp_summary or {}
    if nlp.get("distress_score", 0) >= 70:
        reasons.append("High linguistic distress score")
        if level == "none":
            level = "elevated"
    if nlp.get("crisis_keywords"):
        reasons.append("NLP crisis keywords in conversation")
        level = "critical"

    if wellbeing_score is not None and wellbeing_score < 25:
        reasons.append("Very low well-being score")
        if level in ("none", "watch"):
            level = "elevated"

    if len(phq9) >= 9 and sum(phq9) >= 20 and level == "none":
        reasons.append("Severe PHQ-9 total score")
        level = "elevated"

    is_crisis = level in ("elevated", "critical")
    actions = _crisis_actions(level)
    return CrisisAssessment(is_crisis=is_crisis, level=level, reasons=reasons, actions=actions)


def _crisis_actions(level: str) -> list[str]:
    if level == "none":
        return []
    actions = [
        f"Call {CRISIS_HOTLINE_LABEL}",
        f"Text crisis line: {CRISIS_TEXT_LINE}",
        "Reach out to a trusted friend, family member, or mental health professional immediately",
        "If you are in immediate danger, call emergency services (911 in the US)",
    ]
    if level == "watch":
        return actions[:2]
    return actions


def render_crisis_hotline_md() -> str:
    return f"**{CRISIS_HOTLINE_LABEL}** | **Text:** {CRISIS_TEXT_LINE}"
