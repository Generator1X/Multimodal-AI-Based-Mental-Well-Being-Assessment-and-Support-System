# Talk2Mind — Final Project Documentation

## 1. Introduction

### 1.1 Problem Statement
Mental health issues such as stress, anxiety, depression, sleep disorders, and emotional burnout have increased significantly. Many employees and students experience challenges but remain unaware until conditions become severe. Traditional assessments require professional consultations, making early self-assessment difficult.

### 1.2 Objective
Develop **Talk2Mind**, an AI-powered mental well-being assessment system that analyzes emotional state through visual and speech-based interactions, enabling early identification of concerns and personalized recommendations.

### 1.3 Scope
- 10–15 minute guided assessment session
- Multimodal analysis: face, speech, questionnaires, conversation NLP
- Mental Well-Being Score (0–100)
- Progress tracking over multiple sessions
- Crisis detection and resource display

**Disclaimer:** This system provides wellness insights only. It is not a medical diagnosis tool.

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit Dashboard                       │
│  Home | Assessment (15 steps) | Results | Progress | About  │
└──────────────────────────┬──────────────────────────────────┘
                           │
     ┌─────────────────────┼─────────────────────┐
     ▼                     ▼                     ▼
┌─────────┐         ┌───────────┐         ┌────────────┐
│ Facial  │         │  Speech   │         │Questionnaire│
│ CNN FER │         │ MFCC+RF   │         │ PHQ9 GAD7  │
└────┬────┘         └─────┬─────┘         │ DASS-21    │
     │                    │               └──────┬─────┘
     └──────────┬─────────┴──────────────────────┘
                ▼
         ┌──────────────┐     ┌─────────────┐
         │ NLP Analysis │────▶│ XGBoost     │
         │ + Conversation│     │ Fusion      │
         └──────────────┘     └──────┬──────┘
                                     ▼
                              Well-Being Score
                              Indicators + Recs
                                     │
                                     ▼
                              SQLite Database
```

Optional: **FastAPI** REST API at `backend/api/main.py` (port 8000)

---

## 3. Methodology

### 3.1 Modalities

| Modality | Technique | Output |
|----------|-----------|--------|
| Facial | OpenCV + TensorFlow CNN | 7 emotion probabilities |
| Speech | librosa MFCC + RandomForest | 8 emotion probabilities |
| Questionnaire | PHQ-9, GAD-7, DASS-21 | Normalized sub-scores |
| NLP | Lexicon sentiment + distress | Sentiment, topics, crisis keywords |
| Fusion | XGBoost on 27 features | Well-being score 0–100 |

### 3.2 Assessment Flow (15 steps)
1. Consent → 2. Mood/sleep → 3–5. Questionnaires → 6–10. AI conversation → 11–12. Voice → 13. Face → 14. Score → 15. Recommendations

### 3.3 Scoring
- **Fusion model** predicts primary score when feature dimensions match
- **Rule-based fallback** combines emotion, questionnaire, and NLP signals
- **Indicators:** stress, anxiety, emotional_fatigue, crisis

---

## 4. Implementation

### 4.1 Tech Stack
- **UI:** Streamlit
- **ML:** TensorFlow, scikit-learn, XGBoost, librosa, OpenCV
- **DB:** SQLite + SQLAlchemy
- **API:** FastAPI (optional)
- **Deploy:** Docker Compose

### 4.2 Project Structure
See `README.md` for full folder layout.

### 4.3 Key Modules
- `src/facial/` — FER training and inference
- `src/speech/` — SER training and inference
- `src/questionnaire.py` — PHQ-9, GAD-7, DASS-21
- `src/fusion/` — Feature extraction, training, scoring
- `src/nlp/` — Text analysis
- `src/conversation/` — Guided dialogue
- `src/crisis/` — Crisis detection
- `src/recommendations.py` — Personalized suggestions

---

## 5. Evaluation

Run: `python -m src.evaluate`

Generates:
- `reports/fer_evaluation.pdf`
- `reports/ser_evaluation.pdf`
- `reports/fusion_evaluation.pdf`
- Confusion matrix PNGs

Metrics stored in `models/metadata.json`.

---

## 6. Results & Discussion

The system successfully integrates four modalities into a single well-being score with actionable recommendations and session history. Model performance depends on dataset quality — real FER2013/RAVDESS recommended over demo data.

---

## 7. Limitations
- Synthetic fusion training labels
- Not clinically validated
- Single-frame facial capture (not continuous video)
- Anonymous sessions only (no multi-user auth)

---

## 8. Future Work
- Real clinical multimodal datasets
- Wav2Vec2 / transformer SER
- Mobile deployment
- Clinician dashboard
- HIPAA-compliant cloud hosting

---

## 9. Conclusion

Talk2Mind fulfills the project objective of an AI-powered, accessible mental well-being assessment system with facial, speech, questionnaire, and conversational analysis, fusion-based scoring, recommendations, and progress tracking.

---

## 10. References
- PHQ-9, GAD-7, DASS-21 — validated public instruments
- FER2013 — facial emotion dataset
- RAVDESS — speech emotion dataset
- Talk2Mind Concept Note (TalktoMind.pdf)
