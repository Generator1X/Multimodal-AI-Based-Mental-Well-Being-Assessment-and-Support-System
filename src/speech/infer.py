"""Speech emotion model inference."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from src.speech.preprocess import extract_feature_vector, load_audio, trim_silence
from src.utils import SER_EMOTIONS, SER_MODEL_PATH


_bundle = None


def load_ser_model(model_path: Path | None = None) -> dict | None:
    global _bundle
    if _bundle is not None:
        return _bundle
    path = model_path or SER_MODEL_PATH
    if not path.exists():
        return None
    with open(path, "rb") as f:
        _bundle = pickle.load(f)
    return _bundle


def predict_audio(audio_input: str | bytes | Path, model_bundle: dict | None = None) -> dict[str, float]:
    """Predict speech emotion probabilities."""
    bundle = model_bundle or load_ser_model()
    y, sr = load_audio(audio_input)
    y = trim_silence(y)
    if len(y) < sr * 0.3:
        return {e: 1.0 / len(SER_EMOTIONS) for e in SER_EMOTIONS}

    features = extract_feature_vector(y, sr).reshape(1, -1)

    if bundle is None:
        return _heuristic_from_audio(y, sr)

    clf = bundle["model"]
    scaler = bundle.get("scaler")
    if scaler is not None:
        features = scaler.transform(features)
    probs = clf.predict_proba(features)[0]
    classes = bundle.get("classes", SER_EMOTIONS)
    return {str(classes[i]): float(probs[i]) for i in range(len(classes))}


def aggregate_predictions(predictions: list[dict[str, float]]) -> dict[str, float]:
    if not predictions:
        return {e: 1.0 / len(SER_EMOTIONS) for e in SER_EMOTIONS}
    agg = {e: 0.0 for e in SER_EMOTIONS}
    for pred in predictions:
        for e in SER_EMOTIONS:
            agg[e] += pred.get(e, 0.0)
    n = len(predictions)
    return {e: agg[e] / n for e in SER_EMOTIONS}


def _heuristic_from_audio(y: np.ndarray, sr: int) -> dict[str, float]:
    """Fallback when model not trained."""
    rms = float(np.sqrt(np.mean(y ** 2)))
    zcr = float(np.mean(np.abs(np.diff(np.sign(y)))) / 2)
    if rms < 0.02:
        base = {"calm": 0.4, "neutral": 0.3, "sad": 0.15, "happy": 0.05, "angry": 0.04, "fearful": 0.03, "disgust": 0.02, "surprised": 0.01}
    elif zcr > 0.1:
        base = {"angry": 0.3, "fearful": 0.2, "surprised": 0.2, "happy": 0.1, "neutral": 0.1, "sad": 0.05, "calm": 0.03, "disgust": 0.02}
    else:
        base = {"neutral": 0.35, "calm": 0.25, "happy": 0.2, "sad": 0.08, "angry": 0.05, "fearful": 0.04, "surprised": 0.02, "disgust": 0.01}
    total = sum(base.values())
    return {k: v / total for k, v in base.items()}
