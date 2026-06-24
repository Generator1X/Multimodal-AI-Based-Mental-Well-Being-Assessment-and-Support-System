# Talk2Mind — Final Presentation Outline

## Slide 1: Title
- Talk2Mind — Multimodal AI Mental Well-Being Assessment
- Team name, date, institution

## Slide 2: Problem Statement
- Rising stress, anxiety, depression among students and employees
- Traditional assessment requires professionals — early self-assessment is hard
- Need for accessible, multimodal wellness tools

## Slide 3: Objectives
- Analyze emotional state via face, speech, and questionnaires
- Generate Mental Well-Being Score
- Provide personalized recommendations
- Track progress over time

## Slide 4: System Architecture
- Diagram: User → Streamlit UI → FER + SER + Questionnaires → Fusion → Score + Recommendations
- SQLite for session history

## Slide 5: Datasets
- FER2013 (facial emotions, 7 classes)
- RAVDESS (speech emotions, 8 classes)
- PHQ-9, GAD-7, DASS-21 (validated instruments)
- Synthetic fusion dataset for multimodal training

## Slide 6: Facial Emotion Recognition
- CNN architecture (3 conv blocks + dense)
- 48×48 grayscale, OpenCV face detection
- Metrics: accuracy, macro F1, confusion matrix

## Slide 7: Speech Emotion Recognition
- MFCC + chroma + spectral features
- Random Forest classifier
- Metrics: weighted accuracy, confusion matrix

## Slide 8: Questionnaire Module
- PHQ-9, GAD-7, DASS-21 scoring
- Severity bands and normalized sub-scores

## Slide 9: Multimodal Fusion
- 22-dimensional feature vector
- XGBoost regressor → Well-Being Score (0–100)
- Ablation: face-only vs speech-only vs questionnaire vs fused

## Slide 10: Recommendation Engine
- Rule-based personalized suggestions
- Categories: stress, anxiety, sleep, mindfulness, professional

## Slide 11: User Interface Demo
- Screenshots: Home, Assessment wizard, Results gauge, Progress chart

## Slide 12: Evaluation Results
- FER / SER / Fusion metrics table
- Ablation study MAE comparison

## Slide 13: Limitations
- Not a medical diagnosis
- Synthetic fusion labels
- Demo data fallback when Kaggle unavailable

## Slide 14: Future Work
- Real clinical multimodal datasets
- Transformer-based SER, mobile app, therapist dashboard

## Slide 15: Conclusion & Demo
- Live 10-minute walkthrough
- Q&A

## Demo Script (10 min)
1. Start assessment, accept consent (30s)
2. Complete mood sliders + PHQ-9/GAD-7/DASS-21 (3 min)
3. Record two voice prompts (2 min)
4. Capture/upload face image (1 min)
5. View score, indicators, recommendations (2 min)
6. Show progress chart from previous sessions (1 min)
