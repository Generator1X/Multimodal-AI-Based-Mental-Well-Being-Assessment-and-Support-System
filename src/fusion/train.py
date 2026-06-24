"""Train multimodal fusion model on synthetic sessions."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.fusion.extract_features import build_feature_vector  # noqa: E402
from src.questionnaire import compute_all_scores  # noqa: E402
from src.utils import (  # noqa: E402
    FER_EMOTIONS,
    FUSION_MODEL_PATH,
    METADATA_PATH,
    RANDOM_SEED,
    SER_EMOTIONS,
    SYNTHETIC_DATA_DIR,
    ensure_directories,
    load_json,
    save_json,
)


def _proxy_wellbeing_label(
    fer: dict[str, float],
    ser: dict[str, float],
    phq9_norm: float,
    gad7_norm: float,
    dass_str: float,
    mood: float,
    sleep: float,
) -> float:
    """Rule-based proxy label for supervised fusion training."""
    neg = sum(fer.get(e, 0) for e in ("sad", "fear", "angry")) / 3
    neg += sum(ser.get(e, 0) for e in ("sad", "fearful", "angry")) / 3
    pos = sum(fer.get(e, 0) for e in ("happy", "neutral")) / 2
    pos += sum(ser.get(e, 0) for e in ("happy", "calm")) / 2

    burden = (phq9_norm * 0.35 + gad7_norm * 0.35 + min(100, dass_str * 2.5) * 0.3) / 100
    mood_f = (mood / 10 + sleep / 10) / 2

    score = 100 * (0.25 * mood_f + 0.25 * pos + 0.25 * (1 - neg) + 0.25 * (1 - burden))
    noise = np.random.normal(0, 3)
    return float(np.clip(score + noise, 0, 100))


def generate_synthetic_sessions(n: int = 2000) -> pd.DataFrame:
    """Generate synthetic multimodal sessions for fusion training."""
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []

    for i in range(n):
        probs_fer = rng.dirichlet(np.ones(len(FER_EMOTIONS)))
        fer = {FER_EMOTIONS[i]: float(probs_fer[i]) for i in range(len(FER_EMOTIONS))}
        probs_ser = rng.dirichlet(np.ones(len(SER_EMOTIONS)))
        ser = {SER_EMOTIONS[i]: float(probs_ser[i]) for i in range(len(SER_EMOTIONS))}

        phq9 = [int(rng.integers(0, 4)) for _ in range(9)]
        gad7 = [int(rng.integers(0, 4)) for _ in range(7)]
        dass21 = [int(rng.integers(0, 4)) for _ in range(21)]
        q_scores = compute_all_scores(phq9, gad7, dass21)

        mood = float(rng.uniform(1, 10))
        sleep = float(rng.uniform(1, 10))
        duration = float(rng.uniform(8, 15))

        nlp_summary = {
            "sentiment_score": float(rng.uniform(-1, 1)),
            "distress_score": float(rng.uniform(0, 80)),
            "anxiety_cue": float(rng.uniform(0, 1)),
            "stress_cue": float(rng.uniform(0, 1)),
            "sleep_cue": float(rng.uniform(0, 1)),
        }

        wellbeing = _proxy_wellbeing_label(
            fer, ser, q_scores.phq9_norm, q_scores.gad7_norm,
            q_scores.dass_str, mood, sleep,
        )
        # Adjust wellbeing down if high NLP distress
        wellbeing = float(np.clip(wellbeing - nlp_summary["distress_score"] * 0.15, 0, 100))

        features = build_feature_vector(fer, ser, q_scores, mood, sleep, duration, nlp_summary=nlp_summary)
        row = {f"f_{j}": features[j] for j in range(len(features))}
        row["wellbeing_score"] = wellbeing
        row["session_id"] = i
        rows.append(row)

    return pd.DataFrame(rows)


def train() -> dict:
    ensure_directories()
    np.random.seed(RANDOM_SEED)

    df = generate_synthetic_sessions(n=2500)
    out_path = SYNTHETIC_DATA_DIR / "fusion_sessions.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    feature_cols = [c for c in df.columns if c.startswith("f_")]
    X = df[feature_cols].values
    y = df["wellbeing_score"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED,
    )

    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=RANDOM_SEED,
        objective="reg:squarederror",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    bundle = {"model": model, "feature_cols": feature_cols}
    with open(FUSION_MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    metadata = load_json(METADATA_PATH)
    metadata["fusion"] = {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "n_sessions": len(df),
        "model_path": str(FUSION_MODEL_PATH),
        "note": "Trained on synthetic multimodal sessions with proxy wellbeing labels",
    }
    save_json(metadata, METADATA_PATH)

    print(f"Fusion model saved. MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.4f}")
    return metadata["fusion"]


if __name__ == "__main__":
    train()
