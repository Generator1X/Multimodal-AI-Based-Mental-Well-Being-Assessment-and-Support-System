"""Train speech emotion classifier on RAVDESS features."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.speech.preprocess import extract_feature_vector, load_audio, trim_silence  # noqa: E402
from src.utils import (  # noqa: E402
    METADATA_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    SER_MODEL_PATH,
    ensure_directories,
    load_json,
    save_json,
)


def _load_split(name: str) -> pd.DataFrame:
    path = PROCESSED_DATA_DIR / f"ser_{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run scripts/prepare_datasets.py first. Missing {path}")
    return pd.read_csv(path)


def _extract_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X_list, y_list = [], []
    for _, row in df.iterrows():
        try:
            y_audio, sr = load_audio(row["path"])
            y_audio = trim_silence(y_audio)
            if len(y_audio) < sr * 0.2:
                continue
            X_list.append(extract_feature_vector(y_audio, sr))
            y_list.append(row["emotion"])
        except Exception:
            continue
    return np.stack(X_list), np.array(y_list)


def train() -> dict:
    ensure_directories()
    np.random.seed(RANDOM_SEED)

    train_df = _load_split("train")
    val_df = _load_split("val")
    test_df = _load_split("test")

    X_train, y_train = _extract_features(train_df)
    X_val, y_val = _extract_features(val_df)
    X_test, y_test = _extract_features(test_df)

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_val_enc = le.transform(y_val)
    y_test_enc = le.transform(y_test)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        random_state=RANDOM_SEED,
        class_weight="balanced",
        n_jobs=-1,
    )
    clf.fit(X_train_s, y_train_enc)

    y_pred = clf.predict(X_test_s)
    acc = float(accuracy_score(y_test_enc, y_pred))
    f1 = float(f1_score(y_test_enc, y_pred, average="weighted"))
    report = classification_report(
        y_test_enc, y_pred,
        target_names=le.classes_.tolist(),
        output_dict=True,
    )

    bundle = {
        "model": clf,
        "scaler": scaler,
        "classes": le.classes_.tolist(),
    }
    with open(SER_MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    metadata = load_json(METADATA_PATH)
    metadata["ser"] = {
        "accuracy": acc,
        "weighted_f1": f1,
        "classification_report": report,
        "classes": le.classes_.tolist(),
        "model_path": str(SER_MODEL_PATH),
    }
    save_json(metadata, METADATA_PATH)

    print(f"SER model saved. Test accuracy: {acc:.4f}, Weighted F1: {f1:.4f}")
    return metadata["ser"]


if __name__ == "__main__":
    train()
