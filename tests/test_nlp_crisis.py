"""Tests for NLP and crisis detection."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.crisis.detector import detect_crisis  # noqa: E402
from src.nlp.analyze import analyze_text, aggregate_text_analyses  # noqa: E402


def test_nlp_negative_sentiment():
    result = analyze_text("I feel sad, hopeless, and exhausted every day")
    assert result.sentiment_score < 0
    assert result.distress_score > 0


def test_nlp_crisis_keywords():
    result = analyze_text("I don't want to live anymore and want to hurt myself")
    assert len(result.crisis_keywords) > 0
    assert "crisis_language" in result.topics


def test_crisis_phq9_item9():
    phq9 = [0] * 8 + [2]
    crisis = detect_crisis(phq9_responses=phq9)
    assert crisis.is_crisis
    assert crisis.level == "critical"


def test_crisis_none():
    crisis = detect_crisis(phq9_responses=[0] * 9, text_responses=["I feel okay today"])
    assert crisis.level == "none"
