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


def main():
    python = sys.executable
    for step in STEPS:
        cmd = [python] + step
        print(f"\n>>> {' '.join(cmd)}")
        subprocess.check_call(cmd, cwd=ROOT)
    print("\nAll training steps complete.")


if __name__ == "__main__":
    main()
