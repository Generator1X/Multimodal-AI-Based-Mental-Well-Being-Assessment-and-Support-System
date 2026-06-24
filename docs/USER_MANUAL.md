# Talk2Mind User Manual

## Installation

1. Install Python 3.10+
2. Open terminal in project folder
3. Run:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   python scripts/download_datasets.py --demo
   python scripts/prepare_datasets.py
   python scripts/train_all.py
   ```

## Launch Application

**Option A:** Double-click `run_app.bat`

**Option B:**
```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501

## Complete an Assessment

1. Click **Start New Assessment** on Home
2. Accept consent (Step 1)
3. Set mood and sleep sliders (Step 2)
4. Complete PHQ-9, GAD-7, DASS-21 (Steps 3–5)
5. Answer 5 AI conversation prompts (Steps 6–10)
6. Record two voice responses (Steps 11–12)
7. Take a photo or upload image (Step 13)
8. Review score and save (Step 14)
9. Read recommendations (Step 15)

## View Results & Progress

- **Results:** Browse past sessions with emotion charts
- **Progress:** See well-being score trend over time
- **Export:** Click "Export session history to CSV" on Progress page

## API (Optional)

```bash
uvicorn backend.api.main:app --port 8000
```
Docs: http://localhost:8000/docs

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Camera not working | Use image upload instead |
| Mic not working | Type responses in conversation steps |
| Low FER accuracy | Download real FER2013 and retrain |
| Module not found | Activate venv and pip install -r requirements.txt |

## Crisis Resources

If the app shows a crisis alert, call **988** (US) or your local emergency number.
