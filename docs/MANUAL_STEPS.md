# Talk2Mind — Manual Steps Checklist

Complete these steps yourself. Everything else is implemented in the codebase.

---

## Required before final submission

### 1. Download real datasets (recommended for better accuracy)

Demo data works for the app, but for your **report/viva** you should use real datasets:

| Dataset | Link | Place files in |
|---------|------|----------------|
| FER2013 | https://www.kaggle.com/datasets/msambare/fer2013 | `data/raw/fer2013/fer2013.csv` |
| RAVDESS | https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio | `data/raw/ravdess/*.wav` |

**Steps:**
1. Create a free Kaggle account
2. Download both datasets
3. Extract to the folders above
4. Retrain models:
   ```bash
   python scripts/prepare_datasets.py
   python scripts/train_all.py
   ```

---

### 2. Push to GitHub

Git is initialized locally. You must:

```bash
cd "d:\DATA VIDHVAN INTERNSHIP\BIG PROJECT"
git add .
git commit -m "Talk2Mind: multimodal mental well-being assessment system"
git remote add origin https://github.com/YOUR_USERNAME/talk2mind.git
git push -u origin master
```

**Note:** Trained models (`.keras`, `.pkl`) are gitignored. Either:
- Upload them as **GitHub Releases**, or
- Document in README that evaluators must run `python scripts/train_all.py`

---

### 3. Create Final PPT Presentation

Slide content is ready in: **`docs/FINAL_PRESENTATION.md`**

**You do:**
1. Open PowerPoint / Google Slides
2. Copy each slide section from that file
3. Add screenshots from the running app:
   - Home page
   - Questionnaire step
   - Conversation step
   - Results with Well-Being Score gauge
   - Progress chart
4. Export as `docs/Talk2Mind_Final_Presentation.pptx`

---

### 4. Record Final Demo Video (10 minutes)

Follow script in **`docs/DEMO.md`**

**You do:**
1. Run `streamlit run app/streamlit_app.py`
2. Screen-record completing one full assessment
3. Show Results and Progress pages
4. Save as `docs/Talk2Mind_Demo.mp4`

---

### 5. Optional: OpenAI for smarter conversation

For GPT-powered empathetic replies:

1. Get API key from https://platform.openai.com
2. Copy `.env.example` to `.env`
3. Set `OPENAI_API_KEY=sk-...`

Without this, rule-based conversation still works.

---

### 6. Optional: Install extra packages

If `pip install` was blocked on your PC, run in an **admin or unrestricted** terminal:

```bash
.\venv\Scripts\pip install python-dotenv fastapi uvicorn pydantic
```

---

## Already done for you (no action needed)

- [x] Facial Emotion Recognition module
- [x] Speech Emotion Analysis module
- [x] PHQ-9, GAD-7, DASS-21 questionnaires
- [x] Multimodal fusion + Well-Being Score
- [x] Recommendation engine + crisis detection
- [x] Streamlit dashboard (15-step session)
- [x] Progress tracking (SQLite)
- [x] FastAPI backend
- [x] Docker setup
- [x] Evaluation reports (PDF)
- [x] Project documentation
- [x] PPT outline + full slide content
- [x] Unit tests (10 passing)
- [x] Training scripts

---

## Quick verification before viva

```bash
.\venv\Scripts\activate
python -m pytest tests/ -v
python -m src.evaluate
streamlit run app/streamlit_app.py
```

Open http://localhost:8501 and complete one assessment end-to-end.
