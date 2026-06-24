"""Rule-based personalized mental wellness recommendations."""

from __future__ import annotations

from dataclasses import dataclass

from src.crisis.detector import render_crisis_hotline_md
from src.utils import CRISIS_DISCLAIMER, DISCLAIMER


@dataclass
class Recommendation:
    category: str
    title: str
    description: str
    priority: int  # 1 = highest


def get_recommendations(
    wellbeing_score: float,
    indicators: dict[str, bool],
    questionnaire: dict | None = None,
    crisis: dict | None = None,
    nlp_summary: dict | None = None,
) -> list[dict]:
    """Return 3-5 actionable recommendations based on score and indicators."""
    recs: list[Recommendation] = []
    q = questionnaire or {}
    crisis = crisis or {}
    nlp = nlp_summary or {}

    if crisis.get("is_crisis") or indicators.get("crisis"):
        recs.append(Recommendation(
            category="crisis",
            title="Immediate support is available",
            description=render_crisis_hotline_md() + " You are not alone — please reach out now.",
            priority=0,
        ))
        for action in crisis.get("actions", [])[:3]:
            recs.append(Recommendation(
                category="crisis",
                title="Crisis action",
                description=action,
                priority=0,
            ))

    if indicators.get("stress") or (q.get("dass_str", 0) > 14) or nlp.get("stress_cue", 0) > 0.3:
        recs.append(Recommendation(
            category="stress",
            title="Practice paced breathing",
            description="Try 4-7-8 breathing for 5 minutes: inhale 4s, hold 7s, exhale 8s.",
            priority=1,
        ))
        recs.append(Recommendation(
            category="exercise",
            title="Schedule movement breaks",
            description="Take a 10-minute walk or stretch break every 2-3 hours during work or study.",
            priority=2,
        ))

    if nlp.get("sleep_cue", 0) > 0.3:
        recs.append(Recommendation(
            category="sleep",
            title="Focus on rest and recovery",
            description="Your responses mention sleep difficulties. Try a consistent bedtime routine and limit screens before bed.",
            priority=2,
        ))

    if indicators.get("anxiety") or (q.get("gad7_raw", 0) > 10):
        recs.append(Recommendation(
            category="mindfulness",
            title="Grounding exercise (5-4-3-2-1)",
            description="Name 5 things you see, 4 you hear, 3 you touch, 2 you smell, 1 you taste.",
            priority=1,
        ))
        recs.append(Recommendation(
            category="lifestyle",
            title="Limit stimulants",
            description="Reduce caffeine and screen time before bed to ease nervous system activation.",
            priority=3,
        ))

    if indicators.get("emotional_fatigue") or (q.get("phq9_raw", 0) > 10):
        recs.append(Recommendation(
            category="sleep",
            title="Improve sleep hygiene",
            description="Keep a consistent sleep schedule, dim lights 1 hour before bed, avoid heavy meals late.",
            priority=1,
        ))
        recs.append(Recommendation(
            category="social",
            title="Reach out to someone you trust",
            description="Share how you feel with a friend, family member, or counselor — connection helps recovery.",
            priority=2,
        ))
        recs.append(Recommendation(
            category="professional",
            title="Consider professional support",
            description="If low mood persists for more than two weeks, speak with a mental health professional.",
            priority=1,
        ))

    if wellbeing_score >= 70 and not any(indicators.values()):
        recs.append(Recommendation(
            category="maintenance",
            title="Keep up healthy routines",
            description="Continue regular exercise, balanced nutrition, and social activities that support your mood.",
            priority=2,
        ))
        recs.append(Recommendation(
            category="mindfulness",
            title="Gratitude journaling",
            description="Write three things you are grateful for each evening to reinforce positive emotional patterns.",
            priority=3,
        ))

    if wellbeing_score < 50:
        recs.append(Recommendation(
            category="professional",
            title="Prioritize self-care and support",
            description="Your well-being score suggests elevated concern. Consider scheduling time with a counselor.",
            priority=1,
        ))

    if not recs:
        recs.append(Recommendation(
            category="general",
            title="Daily mindfulness check-in",
            description="Spend 5 minutes each morning noting your mood and one intention for the day.",
            priority=2,
        ))

    recs.sort(key=lambda r: r.priority)
    unique: list[dict] = []
    seen_titles: set[str] = set()
    for rec in recs:
        if rec.title not in seen_titles:
            seen_titles.add(rec.title)
            unique.append({
                "category": rec.category,
                "title": rec.title,
                "description": rec.description,
                "priority": rec.priority,
            })
        if len(unique) >= 5:
            break

    unique.append({
        "category": "disclaimer",
        "title": "Important notice",
        "description": DISCLAIMER,
        "priority": 99,
    })
    return unique
