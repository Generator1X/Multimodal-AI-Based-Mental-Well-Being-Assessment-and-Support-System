"""Facial emotion model inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.facial.preprocess import detect_face_bgr, preprocess_face
from src.utils import FER_EMOTIONS, FER_MODEL_PATH


_model = None


def load_fer_model(model_path: Path | None = None):
    global _model
    if _model is not None:
        return _model
    path = model_path or FER_MODEL_PATH
    if not path.exists():
        return None
    import tensorflow as tf

    _model = tf.keras.models.load_model(path)
    return _model


def predict_frame(frame_bgr: np.ndarray, model=None) -> dict[str, float]:
    """Predict emotion probabilities from a BGR webcam frame."""
    model = model or load_fer_model()
    face = detect_face_bgr(frame_bgr)
    if face is None:
        return {e: 1.0 / len(FER_EMOTIONS) for e in FER_EMOTIONS}

    if model is None:
        return _heuristic_from_face(face)

    batch = np.expand_dims(preprocess_face(face), axis=0)
    probs = model.predict(batch, verbose=0)[0]
    return {FER_EMOTIONS[i]: float(probs[i]) for i in range(len(FER_EMOTIONS))}


def predict_image_bytes(image_bytes: bytes, model=None) -> dict[str, float]:
    """Predict from uploaded image bytes."""
    import cv2

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return {e: 1.0 / len(FER_EMOTIONS) for e in FER_EMOTIONS}
    return predict_frame(frame, model=model)


def aggregate_predictions(predictions: list[dict[str, float]]) -> dict[str, float]:
    """Mean-aggregate multiple frame predictions."""
    if not predictions:
        return {e: 1.0 / len(FER_EMOTIONS) for e in FER_EMOTIONS}
    agg = {e: 0.0 for e in FER_EMOTIONS}
    for pred in predictions:
        for e in FER_EMOTIONS:
            agg[e] += pred.get(e, 0.0)
    n = len(predictions)
    return {e: agg[e] / n for e in FER_EMOTIONS}


def _heuristic_from_face(face_gray: np.ndarray) -> dict[str, float]:
    """Fallback when model not trained: brightness-based placeholder."""
    mean = float(np.mean(face_gray))
    if mean < 80:
        base = {"sad": 0.35, "fear": 0.2, "neutral": 0.25, "angry": 0.1, "happy": 0.05, "surprise": 0.03, "disgust": 0.02}
    elif mean > 170:
        base = {"happy": 0.4, "surprise": 0.2, "neutral": 0.25, "sad": 0.05, "angry": 0.04, "fear": 0.04, "disgust": 0.02}
    else:
        base = {"neutral": 0.5, "happy": 0.15, "sad": 0.1, "fear": 0.1, "angry": 0.08, "surprise": 0.05, "disgust": 0.02}
    total = sum(base.values())
    return {k: v / total for k, v in base.items()}
