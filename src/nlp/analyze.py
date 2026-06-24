"""Lexicon-based NLP analysis for free-text conversational responses."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

POSITIVE_WORDS = {
    "good", "great", "happy", "better", "calm", "peaceful", "grateful", "hopeful",
    "relaxed", "fine", "okay", "ok", "well", "joy", "love", "excited", "motivated",
    "confident", "rested", "refreshed", "positive", "optimistic", "content",
}

NEGATIVE_WORDS = {
    "bad", "sad", "depressed", "anxious", "worried", "stress", "stressed", "tired",
    "exhausted", "hopeless", "worthless", "empty", "lonely", "afraid", "scared",
    "angry", "upset", "overwhelmed", "miserable", "unhappy", "panic", "nervous",
    "hurt", "pain", "crying", "breakdown", "failure", "useless", "numb",
}

DISTRESS_WORDS = {
    "can't cope", "cannot cope", "give up", "no point", "end it", "kill myself",
    "want to die", "better off dead", "self harm", "self-harm", "cut myself",
    "suicide", "suicidal", "don't want to live", "do not want to live",
    "no reason to live", "hurt myself", "harm myself",
}

ANXIETY_WORDS = {"panic", "anxious", "worry", "worried", "nervous", "overthinking", "restless", "on edge"}
STRESS_WORDS = {"stress", "stressed", "pressure", "burnout", "overwhelmed", "deadline", "exhausted"}
SLEEP_WORDS = {"insomnia", "sleepless", "can't sleep", "cannot sleep", "nightmare", "restless night"}


@dataclass
class TextAnalysis:
    sentiment_score: float  # -1 to 1
    distress_score: float   # 0 to 100
    anxiety_cue: float      # 0 to 1
    stress_cue: float       # 0 to 1
    sleep_cue: float        # 0 to 1
    word_count: int
    crisis_keywords: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "sentiment_score": round(self.sentiment_score, 3),
            "distress_score": round(self.distress_score, 2),
            "anxiety_cue": round(self.anxiety_cue, 3),
            "stress_cue": round(self.stress_cue, 3),
            "sleep_cue": round(self.sleep_cue, 3),
            "word_count": self.word_count,
            "crisis_keywords": self.crisis_keywords,
            "topics": self.topics,
        }


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def _phrase_hits(text: str, phrases: set[str]) -> int:
    lower = text.lower()
    return sum(1 for p in phrases if p in lower)


def analyze_text(text: str) -> TextAnalysis:
    """Analyze free-text for sentiment, distress, and topical cues."""
    if not text or not text.strip():
        return TextAnalysis(0.0, 0.0, 0.0, 0.0, 0.0, 0)

    tokens = _tokenize(text)
    word_count = len(tokens)
    if word_count == 0:
        return TextAnalysis(0.0, 0.0, 0.0, 0.0, 0.0, 0)

    pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    sentiment = (pos - neg) / max(pos + neg, 1)

    crisis_kw = [p for p in DISTRESS_WORDS if p in text.lower()]
    distress = min(100.0, (neg / word_count) * 200 + len(crisis_kw) * 25)

    anxiety = min(1.0, (_phrase_hits(text, ANXIETY_WORDS) + sum(1 for t in tokens if t in ANXIETY_WORDS)) / 5)
    stress = min(1.0, (_phrase_hits(text, STRESS_WORDS) + sum(1 for t in tokens if t in STRESS_WORDS)) / 5)
    sleep = min(1.0, (_phrase_hits(text, SLEEP_WORDS) + sum(1 for t in tokens if t in SLEEP_WORDS)) / 3)

    topics = []
    if sleep > 0.2:
        topics.append("sleep")
    if stress > 0.2:
        topics.append("stress")
    if anxiety > 0.2:
        topics.append("anxiety")
    if sentiment < -0.3:
        topics.append("low_mood")
    if crisis_kw:
        topics.append("crisis_language")

    return TextAnalysis(
        sentiment_score=float(sentiment),
        distress_score=float(distress),
        anxiety_cue=float(anxiety),
        stress_cue=float(stress),
        sleep_cue=float(sleep),
        word_count=word_count,
        crisis_keywords=crisis_kw,
        topics=topics,
    )


def aggregate_text_analyses(analyses: list[TextAnalysis]) -> dict:
    """Combine multiple text analyses into session-level NLP summary."""
    if not analyses:
        return {
            "sentiment_score": 0.0,
            "distress_score": 0.0,
            "anxiety_cue": 0.0,
            "stress_cue": 0.0,
            "sleep_cue": 0.0,
            "word_count": 0,
            "crisis_keywords": [],
            "topics": [],
        }

    all_kw: list[str] = []
    all_topics: list[str] = []
    for a in analyses:
        all_kw.extend(a.crisis_keywords)
        all_topics.extend(a.topics)

    return {
        "sentiment_score": round(sum(a.sentiment_score for a in analyses) / len(analyses), 3),
        "distress_score": round(max(a.distress_score for a in analyses), 2),
        "anxiety_cue": round(sum(a.anxiety_cue for a in analyses) / len(analyses), 3),
        "stress_cue": round(sum(a.stress_cue for a in analyses) / len(analyses), 3),
        "sleep_cue": round(sum(a.sleep_cue for a in analyses) / len(analyses), 3),
        "word_count": sum(a.word_count for a in analyses),
        "crisis_keywords": list(set(all_kw)),
        "topics": list(set(all_topics)),
    }
