"""End-to-end: download datasets (if needed), prepare, train all models."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def run(args: list[str]) -> None:
    cmd = [PYTHON] + args
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def main() -> None:
    run(["scripts/download_kaggle_datasets.py"])
    run(["scripts/prepare_datasets.py"])
    run(["-m", "src.facial.train"])
    run(["-m", "src.speech.train"])
    run(["-m", "src.fusion.train"])
    run(["-m", "src.evaluate"])
    print("\n=== All datasets downloaded and models trained ===", flush=True)


if __name__ == "__main__":
    main()
