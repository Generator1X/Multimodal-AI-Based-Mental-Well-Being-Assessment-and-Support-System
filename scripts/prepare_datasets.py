"""Prepare train/val/test splits from raw datasets."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import (  # noqa: E402
    AUDIO_SAMPLE_RATE,
    FER_EMOTIONS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RANDOM_SEED,
    SER_EMOTIONS,
    ensure_directories,
)

RAVDESS_EMOTION_MAP = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}


def prepare_fer_splits() -> dict:
    """Load FER2013 CSV and create numpy arrays for training."""
    csv_path = RAW_DATA_DIR / "fer2013" / "fer2013.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"FER2013 not found at {csv_path}. Run scripts/download_datasets.py --demo")

    df = pd.read_csv(csv_path)
    if "emotion" not in df.columns:
        raise ValueError("FER CSV must have 'emotion' column")

    def parse_pixels(row):
        pixels = np.array(row["pixels"].split(), dtype=np.float32)
        return pixels.reshape(48, 48, 1) / 255.0

    splits = {}
    for usage, key in [("Training", "train"), ("PublicTest", "val"), ("PrivateTest", "test")]:
        if "Usage" in df.columns:
            subset = df[df["Usage"] == usage]
        else:
            subset = df.sample(frac=0.1 if key != "train" else 0.8, random_state=RANDOM_SEED)
        if len(subset) == 0 and key == "train":
            subset = df.sample(frac=0.8, random_state=RANDOM_SEED)
        elif len(subset) == 0:
            subset = df.sample(frac=0.1, random_state=RANDOM_SEED)

        X = np.stack([parse_pixels(r) for _, r in subset.iterrows()])
        y = subset["emotion"].values.astype(np.int32)
        splits[key] = {"X": X, "y": y}

    out_dir = PROCESSED_DATA_DIR / "fer"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, data in splits.items():
        np.save(out_dir / f"X_{key}.npy", data["X"])
        np.save(out_dir / f"y_{key}.npy", data["y"])

    stats = {
        "n_train": len(splits["train"]["y"]),
        "n_val": len(splits["val"]["y"]),
        "n_test": len(splits["test"]["y"]),
        "emotions": FER_EMOTIONS,
    }
    return stats


def _generate_demo_wav(path: Path, emotion: str, duration: float = 2.5) -> None:
    """Synthesize emotion-distinctive demo audio."""
    sr = AUDIO_SAMPLE_RATE
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    rng = np.random.default_rng(hash(str(path)) % (2**32))

    freq_map = {
        "happy": 440, "sad": 220, "angry": 330, "fearful": 280,
        "calm": 200, "neutral": 260, "disgust": 180, "surprised": 520,
    }
    f0 = freq_map.get(emotion, 260)
    y = 0.3 * np.sin(2 * np.pi * f0 * t)
    y += 0.1 * np.sin(2 * np.pi * (f0 * 1.5) * t)
    if emotion in ("angry", "fearful"):
        y += 0.05 * rng.normal(0, 1, len(t))
    if emotion == "sad":
        y *= np.linspace(1, 0.5, len(t))
    y = y / (np.max(np.abs(y)) + 1e-8) * 0.8
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, y.astype(np.float32), sr)


def prepare_ravdess_manifest() -> dict:
    """Build RAVDESS file list with emotion labels; generate demo WAV if missing."""
    rav_dir = RAW_DATA_DIR / "ravdess"
    rav_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = PROCESSED_DATA_DIR / "ravdess_manifest.csv"

    wav_files = list(rav_dir.glob("**/*.wav"))
    if not wav_files and manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        for _, row in manifest.iterrows():
            p = Path(row["path"])
            if not p.exists():
                _generate_demo_wav(p, row["emotion"])
        wav_files = list(rav_dir.glob("**/*.wav"))

    if not wav_files:
        emotions = SER_EMOTIONS
        rows = []
        for i, emo in enumerate(emotions * 40):
            fname = f"demo_{emo}_{i:03d}.wav"
            fpath = rav_dir / fname
            _generate_demo_wav(fpath, emo)
            rows.append({"path": str(fpath), "emotion": emo, "filename": fname})
        manifest = pd.DataFrame(rows)
    else:
        rows = []
        for fpath in wav_files:
            emotion = _parse_ravdess_emotion(fpath.name)
            rows.append({"path": str(fpath), "emotion": emotion, "filename": fpath.name})
        manifest = pd.DataFrame(rows)

    manifest.to_csv(manifest_path, index=False)

    from sklearn.model_selection import train_test_split

    train_df, temp_df = train_test_split(manifest, test_size=0.2, random_state=RANDOM_SEED, stratify=manifest["emotion"])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=RANDOM_SEED, stratify=temp_df["emotion"])

    train_df.to_csv(PROCESSED_DATA_DIR / "ser_train.csv", index=False)
    val_df.to_csv(PROCESSED_DATA_DIR / "ser_val.csv", index=False)
    test_df.to_csv(PROCESSED_DATA_DIR / "ser_test.csv", index=False)

    return {
        "n_total": len(manifest),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "emotions": sorted(manifest["emotion"].unique().tolist()),
    }


def _parse_ravdess_emotion(filename: str) -> str:
    parts = filename.replace(".wav", "").split("-")
    if len(parts) >= 3 and parts[2] in RAVDESS_EMOTION_MAP:
        return RAVDESS_EMOTION_MAP[parts[2]]
    if filename.startswith("demo_"):
        return filename.split("_")[1]
    return "neutral"


def generate_eda_report(fer_stats: dict, ser_stats: dict) -> Path:
    """Write a simple EDA markdown report."""
    report_path = ROOT / "reports" / "eda_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    content = f"""# Talk2Mind — Dataset EDA Report

## FER2013 (Facial Emotion)

| Split | Samples |
|-------|---------|
| Train | {fer_stats['n_train']} |
| Val   | {fer_stats['n_val']} |
| Test  | {fer_stats['n_test']} |

**Classes:** {', '.join(fer_stats['emotions'])}

## RAVDESS (Speech Emotion)

| Split | Samples |
|-------|---------|
| Train | {ser_stats['n_train']} |
| Val   | {ser_stats['n_val']} |
| Test  | {ser_stats['n_test']} |

**Classes:** {', '.join(ser_stats['emotions'])}

## Questionnaire Instruments

- PHQ-9 (depression, 9 items, score 0-27)
- GAD-7 (anxiety, 7 items, score 0-21)
- DASS-21 (depression/anxiety/stress, 21 items)

## Notes

- Demo synthetic data can be used when Kaggle datasets are unavailable.
- Fusion training uses synthetically combined multimodal sessions.
- See TalktoMind.pdf for full methodology.
"""
    report_path.write_text(content, encoding="utf-8")
    return report_path


def main() -> None:
    ensure_directories()
    print("Preparing FER splits...")
    fer_stats = prepare_fer_splits()
    print(f"FER: {fer_stats}")

    print("Preparing SER manifest...")
    ser_stats = prepare_ravdess_manifest()
    print(f"SER: {ser_stats}")

    report = generate_eda_report(fer_stats, ser_stats)
    print(f"EDA report: {report}")


if __name__ == "__main__":
    main()
