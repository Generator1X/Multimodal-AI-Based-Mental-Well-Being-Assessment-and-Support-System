# Talk2Mind — Dataset EDA Report

## FER2013 (Facial Emotion)

| Split | Samples |
|-------|---------|
| Train | 28709 |
| Val   | 3589 |
| Test  | 3589 |

**Classes:** angry, disgust, fear, happy, sad, surprise, neutral

## RAVDESS (Speech Emotion)

| Split | Samples |
|-------|---------|
| Train | 2430 |
| Val   | 304 |
| Test  | 304 |

**Classes:** angry, calm, disgust, fearful, happy, neutral, sad, surprised

## Questionnaire Instruments

- PHQ-9 (depression, 9 items, score 0-27)
- GAD-7 (anxiety, 7 items, score 0-21)
- DASS-21 (depression/anxiety/stress, 21 items)

## Notes

- Demo synthetic data can be used when Kaggle datasets are unavailable.
- Fusion training uses synthetically combined multimodal sessions.
- See TalktoMind.pdf for full methodology.
