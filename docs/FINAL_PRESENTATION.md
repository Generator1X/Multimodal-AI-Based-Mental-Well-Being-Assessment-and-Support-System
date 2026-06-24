# Talk2Mind — Final Presentation (copy to PowerPoint)

---

## Slide 1: Title
**Talk2Mind**  
Multimodal AI-Based Mental Well-Being Assessment and Support System  

Internship Project | [Your Name] | [Institution] | [Date]

---

## Slide 2: Problem Statement
- Stress, anxiety, depression, sleep disorders, and burnout are rising among students and employees
- Many remain unaware until symptoms become severe
- Professional assessment is costly and inaccessible for early self-screening
- **Need:** AI-powered, accessible, multimodal well-being assessment

---

## Slide 3: Objectives
- Analyze emotional state via **facial expressions** and **speech**
- Capture mental health indicators via **validated questionnaires**
- Fuse multimodal signals into a **Mental Well-Being Score (0–100)**
- Detect **stress, anxiety, emotional fatigue**
- Provide **personalized recommendations**
- Track **progress over time**

---

## Slide 4: System Architecture
```
User → Streamlit Dashboard
         ├── Facial CNN (TensorFlow)
         ├── Speech Classifier (librosa + sklearn)
         ├── Questionnaires (PHQ-9, GAD-7, DASS-21)
         ├── AI Conversation + NLP
         └── XGBoost Fusion → Score + Recommendations
                    ↓
              SQLite (session history)
```
*[Insert architecture diagram screenshot]*

---

## Slide 5: Datasets
| Modality | Dataset | Classes |
|----------|---------|---------|
| Face | FER2013 | 7 emotions |
| Speech | RAVDESS | 8 emotions |
| Questionnaire | PHQ-9, GAD-7, DASS-21 | Depression, anxiety, stress |
| Fusion | Synthetic multimodal sessions | Well-being proxy labels |

---

## Slide 6: Facial Emotion Recognition
- **Pipeline:** OpenCV face detect → 48×48 grayscale → CNN
- **Architecture:** 3 conv blocks + dense + softmax
- **Classes:** angry, disgust, fear, happy, sad, surprise, neutral
- **Metrics:** Accuracy, macro F1, confusion matrix
- *[Insert confusion matrix from reports/fer_confusion_matrix.png]*

---

## Slide 7: Speech Emotion Recognition
- **Features:** MFCC, chroma, spectral contrast, ZCR, RMS
- **Model:** Random Forest classifier
- **Dataset:** RAVDESS (8 emotion classes)
- **Integration:** 2 voice prompts during session
- *[Insert SER confusion matrix]*

---

## Slide 8: Questionnaire Module
- **PHQ-9:** Depression severity (0–27)
- **GAD-7:** Anxiety severity (0–21)
- **DASS-21:** Depression, anxiety, stress subscales
- Severity bands: minimal → severe
- Embedded in guided 15-step assessment wizard

---

## Slide 9: Multimodal Fusion
- **27-dimensional feature vector:** face + speech + questionnaire + NLP + mood
- **Model:** XGBoost regressor
- **Output:** Mental Well-Being Score 0–100
- **Indicators:** stress, anxiety, emotional fatigue, crisis
- Ablation: face-only vs speech-only vs questionnaire vs full fusion

---

## Slide 10: AI Conversation & NLP
- 5 guided conversation prompts (10–15 min session)
- Empathetic AI responses (rule-based + optional OpenAI)
- NLP: sentiment, distress score, topic detection
- Crisis keyword detection → hotline display (988)

---

## Slide 11: Dashboard Demo
*[Insert screenshots]*
- Home page
- PHQ-9 / GAD-7 questionnaire
- AI conversation step
- Well-Being Score gauge
- Recommendations page
- Progress trend chart

---

## Slide 12: Evaluation Results
| Model | Metric | Result |
|-------|--------|--------|
| FER | Test accuracy | See metadata.json |
| SER | Weighted F1 | See metadata.json |
| Fusion | MAE / R² | See metadata.json |

Reports: `reports/fer_evaluation.pdf`, `ser_evaluation.pdf`, `fusion_evaluation.pdf`

---

## Slide 13: Deliverables
- [x] FER module, SER module, Questionnaire
- [x] Fusion model, Scoring engine, Recommendations
- [x] Source code, trained models, GitHub repo
- [x] Documentation, evaluation reports
- [x] Working prototype demonstration

---

## Slide 14: Limitations & Future Work
- Not a medical diagnosis — wellness screening only
- Fusion trained on proxy labels (no real multimodal clinical data)
- Improve FER with real FER2013 and data augmentation
- Mobile app, therapist dashboard, Wav2Vec2 SER

---

## Slide 15: Conclusion & Demo
Talk2Mind enables accessible, multimodal mental well-being self-assessment through conversation, face, speech, and validated questionnaires.

**Thank you — Questions?**

*[Live demo or play demo video]*
