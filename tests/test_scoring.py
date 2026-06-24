"""Tests for questionnaire and scoring logic."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.fusion.score import compute_indicators, rule_based_wellbeing_score  # noqa: E402
from src.questionnaire import compute_all_scores, compute_phq9, compute_gad7  # noqa: E402


def test_phq9_minimal():
    raw, norm, sev = compute_phq9([0] * 9)
    assert raw == 0
    assert sev == "minimal"


def test_phq9_severe():
    raw, norm, sev = compute_phq9([3] * 9)
    assert raw == 27
    assert sev == "severe"


def test_gad7_mild():
    raw, norm, sev = compute_gad7([1] * 7)
    assert raw == 7
    assert sev == "mild"


def test_compute_all_scores():
    scores = compute_all_scores([0] * 9, [0] * 7, [0] * 21)
    assert scores.phq9_raw == 0
    assert scores.gad7_raw == 0
    assert scores.dass_dep == 0


def test_wellbeing_score_range():
    fer = {e: 1/7 for e in ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]}
    ser = {e: 1/8 for e in ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]}
    q = compute_all_scores([0]*9, [0]*7, [0]*21)
    score = rule_based_wellbeing_score(fer, ser, q, self_report_mood=8, sleep_quality=8)
    assert 0 <= score <= 100


def test_indicators_stress():
    fer = {"angry": 0.1, "fear": 0.1, "sad": 0.1, "happy": 0.3, "neutral": 0.3, "surprise": 0.05, "disgust": 0.05}
    ser = {"angry": 0.5, "calm": 0.1, "disgust": 0.05, "fearful": 0.1, "happy": 0.1, "neutral": 0.1, "sad": 0.05, "surprised": 0.0}
    q = {"dass_str": 20, "gad7_raw": 5, "phq9_raw": 5}
    ind = compute_indicators(fer, ser, q)
    assert ind["stress"] is True
