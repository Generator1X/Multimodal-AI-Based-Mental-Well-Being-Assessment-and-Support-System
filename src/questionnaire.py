"""PHQ-9, GAD-7, and DASS-21 mental health questionnaire scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Likert = Literal[0, 1, 2, 3]

PHQ9_QUESTIONS = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself — or that you are a failure",
    "Trouble concentrating on things",
    "Moving or speaking slowly / being fidgety or restless",
    "Thoughts that you would be better off dead or of hurting yourself",
]

GAD7_QUESTIONS = [
    "Feeling nervous, anxious, or on edge",
    "Not being able to stop or control worrying",
    "Worrying too much about different things",
    "Trouble relaxing",
    "Being so restless that it is hard to sit still",
    "Becoming easily annoyed or irritable",
    "Feeling afraid as if something awful might happen",
]

DASS21_QUESTIONS = [
  # Depression (items 3,5,10,13,16,17,21 → indices 2,4,9,12,15,16,20)
  "I couldn't seem to experience any positive feeling at all",
  "I found it difficult to work up the initiative to do things",
  "I felt that I had nothing to look forward to",
  "I felt down-hearted and blue",
  "I was unable to become enthusiastic about anything",
  "I felt I wasn't worth much as a person",
  "I felt that life was meaningless",
  # Anxiety (items 2,4,7,9,15,19,20 → indices 1,3,6,8,14,18,19)
  "I was aware of dryness of my mouth",
  "I experienced breathing difficulty",
  "I experienced trembling",
  "I was worried about situations in which I might panic",
  "I felt I was close to panic",
  "I was aware of the action of my heart without physical exertion",
  "I felt scared without any good reason",
  # Stress (remaining 7 items)
  "I found it hard to wind down",
  "I tended to over-react to situations",
  "I felt that I was using a lot of nervous energy",
  "I found myself getting agitated",
  "I found it difficult to relax",
  "I was intolerant of anything that kept me from getting on with what I was doing",
  "I felt that I was rather touchy",
]

DASS21_DEP_INDICES = [2, 4, 9, 12, 15, 16, 20]
DASS21_ANX_INDICES = [1, 3, 6, 8, 14, 18, 19]
DASS21_STR_INDICES = [0, 5, 7, 10, 11, 13, 17]

LIKERT_LABELS = {
    0: "Not at all",
    1: "Several days",
    2: "More than half the days",
    3: "Nearly every day",
}

DASS_LIKERT_LABELS = {
    0: "Did not apply to me at all",
    1: "Applied to me to some degree, or some of the time",
    2: "Applied to me a considerable degree, or a good part of the time",
    3: "Applied to me very much, or most of the time",
}


@dataclass
class QuestionnaireScores:
    phq9_raw: int
    phq9_norm: float
    phq9_severity: str
    gad7_raw: int
    gad7_norm: float
    gad7_severity: str
    dass_dep: float
    dass_anx: float
    dass_str: float
    dass_dep_severity: str
    dass_anx_severity: str
    dass_str_severity: str

    def to_dict(self) -> dict:
        return {
            "phq9_raw": self.phq9_raw,
            "phq9_norm": self.phq9_norm,
            "phq9_severity": self.phq9_severity,
            "gad7_raw": self.gad7_raw,
            "gad7_norm": self.gad7_norm,
            "gad7_severity": self.gad7_severity,
            "dass_dep": self.dass_dep,
            "dass_anx": self.dass_anx,
            "dass_str": self.dass_str,
            "dass_dep_severity": self.dass_dep_severity,
            "dass_anx_severity": self.dass_anx_severity,
            "dass_str_severity": self.dass_str_severity,
        }


def _validate_responses(responses: list[int], expected: int, name: str) -> None:
    if len(responses) != expected:
        raise ValueError(f"{name} requires {expected} responses, got {len(responses)}")
    for value in responses:
        if value not in (0, 1, 2, 3):
            raise ValueError(f"{name} responses must be 0-3, got {value}")


def _normalize(score: float, max_score: float) -> float:
    """Normalize to 0-100 where higher = worse symptom burden."""
    return round(min(100.0, max(0.0, (score / max_score) * 100)), 2)


def _phq9_severity(score: int) -> str:
    if score <= 4:
        return "minimal"
    if score <= 9:
        return "mild"
    if score <= 14:
        return "moderate"
    if score <= 19:
        return "moderately severe"
    return "severe"


def _gad7_severity(score: int) -> str:
    if score <= 4:
        return "minimal"
    if score <= 9:
        return "mild"
    if score <= 14:
        return "moderate"
    return "severe"


def _dass_severity(score: float) -> str:
    if score <= 9:
        return "normal"
    if score <= 13:
        return "mild"
    if score <= 20:
        return "moderate"
    if score <= 27:
        return "severe"
    return "extremely severe"


def compute_phq9(responses: list[int]) -> tuple[int, float, str]:
    _validate_responses(responses, 9, "PHQ-9")
    raw = sum(responses)
    return raw, _normalize(raw, 27), _phq9_severity(raw)


def compute_gad7(responses: list[int]) -> tuple[int, float, str]:
    _validate_responses(responses, 7, "GAD-7")
    raw = sum(responses)
    return raw, _normalize(raw, 21), _gad7_severity(raw)


def compute_dass21(responses: list[int]) -> tuple[float, float, float, str, str, str]:
    _validate_responses(responses, 21, "DASS-21")
    dep = sum(responses[i] for i in DASS21_DEP_INDICES) * 2
    anx = sum(responses[i] for i in DASS21_ANX_INDICES) * 2
    stress = sum(responses[i] for i in DASS21_STR_INDICES) * 2
    return (
        float(dep),
        float(anx),
        float(stress),
        _dass_severity(dep),
        _dass_severity(anx),
        _dass_severity(stress),
    )


def compute_all_scores(
    phq9: list[int],
    gad7: list[int],
    dass21: list[int],
) -> QuestionnaireScores:
    phq9_raw, phq9_norm, phq9_sev = compute_phq9(phq9)
    gad7_raw, gad7_norm, gad7_sev = compute_gad7(gad7)
    dep, anx, stress, dep_sev, anx_sev, str_sev = compute_dass21(dass21)
    return QuestionnaireScores(
        phq9_raw=phq9_raw,
        phq9_norm=phq9_norm,
        phq9_severity=phq9_sev,
        gad7_raw=gad7_raw,
        gad7_norm=gad7_norm,
        gad7_severity=gad7_sev,
        dass_dep=dep,
        dass_anx=anx,
        dass_str=stress,
        dass_dep_severity=dep_sev,
        dass_anx_severity=anx_sev,
        dass_str_severity=str_sev,
    )
