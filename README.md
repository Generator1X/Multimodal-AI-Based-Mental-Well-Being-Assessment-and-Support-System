# Talk2Mind — Multimodal AI Mental Well-Being Assessment

Production-grade mental wellness assessment using **Python + Streamlit + FastAPI + ML** — adapted from the full-stack spec to our proven internship stack.

## Architecture

```
User → Streamlit UI (app/) ──┬── Facial CNN (TensorFlow)
                              ├── Speech classifier (librosa + sklearn)
                              ├── Questionnaires (PHQ-9, GAD-7, DASS-21)
                              ├── AI Conversation + NLP (src/nlp/)
                              ├── Crisis Detection (src/crisis/)
                              └── Fusion Score (XGBoost) → SQLite

Optional: FastAPI REST API (backend/api/) on port 8000
```

## Features

- **10–15 min guided session** with 15 steps
- **Facial emotion** via webcam (OpenCV + TensorFlow CNN)
- **Speech emotion** via microphone (librosa MFCC + RandomForest)
- **Validated questionnaires** PHQ-9, GAD-7, DASS-21
- **AI-guided conversation** (5 prompts, empathetic responses)
- **NLP text analysis** (sentiment, distress, topic cues)
- **Crisis detection** (PHQ-9 item 9, keyword NLP, hotline display)
- **Mental Well-Being Score** 0–100 (multimodal XGBoost fusion)
- **Personalized recommendations** + progress tracking

## Quick Start

```bash
cd "BIG PROJECT"
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env

# Prepare data & train models
python scripts/download_datasets.py --demo
python scripts/prepare_datasets.py
python scripts/train_all.py

# Run UI
streamlit run app/streamlit_app.py

# Run API (optional)
uvicorn backend.api.main:app --reload --port 8000
```

## Docker

```bash
docker-compose up --build
```

- UI: http://localhost:8501
- API: http://localhost:8000/docs

## Project Structure

```
BIG PROJECT/
├── app/                    # Streamlit UI
│   ├── streamlit_app.py
│   └── components/         # Assessment UI helpers
├── backend/api/            # FastAPI REST API
├── src/
│   ├── facial/             # FER model
│   ├── speech/             # SER model
│   ├── fusion/             # Multimodal scoring
│   ├── nlp/                # Text analysis
│   ├── conversation/       # Guided dialogue engine
│   ├── crisis/             # Crisis detection
│   ├── questionnaire.py
│   ├── recommendations.py
│   └── database.py
├── scripts/                # Data & training pipelines
├── models/                 # Trained artifacts
├── data/                   # Datasets
├── reports/                # Evaluation PDFs
└── tests/
```

## Tech Stack (Our Implementation)

| Spec Layer | Our Stack |
|------------|-----------|
| Frontend | Streamlit (instead of React) |
| Backend API | FastAPI (optional layer) |
| Database | SQLite + SQLAlchemy |
| ML | TensorFlow, sklearn, XGBoost, librosa |
| NLP | Lexicon-based + optional OpenAI |
| Auth | Anonymous sessions (extensible) |
| Deploy | Docker Compose |

## Optional OpenAI

Set `OPENAI_API_KEY` in `.env` for GPT-enhanced conversation responses. Without it, rule-based empathetic replies are used.

## Deliverables Checklist

See **[docs/MANUAL_STEPS.md](docs/MANUAL_STEPS.md)** for what you must do manually (GitHub, PPT file, demo video, real datasets).

| Deliverable | Location |
|-------------|----------|
| Final report | `docs/FINAL_PROJECT_REPORT.md` + `reports/final_project_documentation.pdf` |
| PPT content | `docs/FINAL_PRESENTATION.md` (copy to PowerPoint) |
| User manual | `docs/USER_MANUAL.md` |
| Evaluation PDFs | `reports/fer_evaluation.pdf`, `ser_evaluation.pdf`, `fusion_evaluation.pdf` |
| Demo script | `docs/DEMO.md` |

## Disclaimer

Talk2Mind provides wellness insights only — not a medical diagnosis. In crisis, call **988** (US) or local emergency services.
