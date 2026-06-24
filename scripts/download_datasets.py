"""Download or generate demo datasets for Talk2Mind."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import (  # noqa: E402
    FER_EMOTIONS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SER_EMOTIONS,
    ensure_directories,
)


def generate_demo_fer(n_per_class: int = 200) -> pd.DataFrame:
    """Generate synthetic FER-like grayscale images metadata + pixel arrays."""
    rows = []
    for label_idx, emotion in enumerate(FER_EMOTIONS):
        for i in range(n_per_class):
            rng = np.random.default_rng(hash(f"{emotion}_{i}") % (2**32))
            base = rng.integers(40, 200, size=(48, 48), dtype=np.uint8)
            if emotion == "happy":
                base = np.clip(base.astype(np.int16) + 30, 0, 255).astype(np.uint8)
            elif emotion in ("sad", "fear"):
                base = np.clip(base.astype(np.int16) - 25, 0, 255).astype(np.uint8)
            pixels = " ".join(map(str, base.flatten()))
            usage = "Training" if i < int(n_per_class * 0.8) else ("PublicTest" if i < int(n_per_class * 0.9) else "PrivateTest")
            rows.append({"emotion": label_idx, "pixels": pixels, "Usage": usage})
    return pd.DataFrame(rows)


def generate_demo_ravdess_manifest(n_files: int = 400) -> pd.DataFrame:
    """Create manifest for demo audio; actual WAV files generated in prepare step."""
    emotions_map = {
        1: "neutral", 2: "calm", 3: "happy", 4: "sad",
        5: "angry", 6: "fearful", 7: "disgust", 8: "surprised",
    }
    rows = []
    rng = np.random.default_rng(42)
    for i in range(n_files):
        emo_id = int(rng.integers(1, 9))
        actor = int(rng.integers(1, 25))
        fname = f"03-01-{emo_id:02d}-01-01-{actor:02d}.wav"
        rows.append({
            "filename": fname,
            "emotion": emotions_map[emo_id],
            "actor": actor,
            "path": str(RAW_DATA_DIR / "ravdess" / fname),
        })
    return pd.DataFrame(rows)


def print_manual_instructions() -> None:
    print("\n=== Manual Dataset Download Instructions ===\n")
    print("1. FER2013: https://www.kaggle.com/datasets/msambare/fer2013")
    print(f"   Place fer2013.csv in: {RAW_DATA_DIR / 'fer2013' / 'fer2013.csv'}\n")
    print("2. RAVDESS: https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio")
    print(f"   Extract WAV files to: {RAW_DATA_DIR / 'ravdess'}")
    print("3. CREMA-D (optional): https://www.kaggle.com/datasets/ejlok1/cremad")
    print(f"   Extract to: {RAW_DATA_DIR / 'cremad'}")
    print("Or run with --demo to generate synthetic data for development.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download or generate Talk2Mind datasets")
    parser.add_argument("--demo", action="store_true", help="Generate demo/synthetic datasets")
    parser.add_argument("--instructions", action="store_true", help="Print manual download instructions")
    args = parser.parse_args()

    ensure_directories()

    if args.instructions:
        print_manual_instructions()
        return

    fer_dir = RAW_DATA_DIR / "fer2013"
    rav_dir = RAW_DATA_DIR / "ravdess"
    fer_dir.mkdir(parents=True, exist_ok=True)
    rav_dir.mkdir(parents=True, exist_ok=True)

    if args.demo or not (fer_dir / "fer2013.csv").exists():
        print("Generating demo FER2013 dataset...")
        df = generate_demo_fer(n_per_class=150)
        out = fer_dir / "fer2013.csv"
        df.to_csv(out, index=False)
        print(f"Saved {len(df)} rows to {out}")

    if args.demo or not list(rav_dir.glob("*.wav")):
        print("Generating demo RAVDESS manifest and placeholder audio...")
        manifest = generate_demo_ravdess_manifest(n_files=320)
        manifest_path = PROCESSED_DATA_DIR / "ravdess_manifest.csv"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(manifest_path, index=False)
        print(f"Saved manifest to {manifest_path}")
        print("Run scripts/prepare_datasets.py to generate demo WAV files.")

    print_manual_instructions()
    print("Done.")


if __name__ == "__main__":
    main()
