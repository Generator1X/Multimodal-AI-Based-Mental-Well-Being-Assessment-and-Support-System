"""Run full Talk2Mind training pipeline."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STEPS = [
    ["scripts/download_datasets.py", "--demo"],
    ["scripts/prepare_datasets.py"],
    ["-m", "src.facial.train"],
    ["-m", "src.speech.train"],
    ["-m", "src.fusion.train"],
    ["-m", "src.evaluate"],
    ["scripts/generate_documentation.py"],
]


def _has_real_data() -> bool:
    fer = ROOT / "data" / "raw" / "fer2013"
    rav = ROOT / "data" / "raw" / "ravdess"
    fer_ok = (fer / "fer2013.csv").exists() or any(fer.glob("train/*/*.jpg"))
    rav_ok = any(rav.glob("**/*.wav"))
    return fer_ok and rav_ok


def main():
    python = sys.executable
    steps = STEPS
    if _has_real_data():
        steps = [s for s in STEPS if s != ["scripts/download_datasets.py", "--demo"]]
        print("Real datasets detected — skipping demo download.")
    for step in steps:
        cmd = [python] + step
        print(f"\n>>> {' '.join(cmd)}")
        subprocess.check_call(cmd, cwd=ROOT)
    print("\nAll training steps complete.")


if __name__ == "__main__":
    main()
