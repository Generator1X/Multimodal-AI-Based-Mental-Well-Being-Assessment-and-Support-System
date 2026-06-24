"""Download Talk2Mind datasets via Kaggle API (KGAT token / kagglesdk).

Auth (any one works):
  - Env: KAGGLE_API_TOKEN=KGAT_...
  - File: ~/.kaggle/access_token

Usage:
  python scripts/download_kaggle_datasets.py
  python scripts/download_kaggle_datasets.py --dataset fer
  python scripts/download_kaggle_datasets.py --dataset ravdess
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kagglesdk import KaggleClient, get_access_token_from_env
from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

from src.utils import RAW_DATA_DIR, ensure_directories  # noqa: E402

DATASETS = {
    "fer": {
        "owner": "msambare",
        "slug": "fer2013",
        "dest_dir": RAW_DATA_DIR / "fer2013",
        "zip_name": "fer2013.zip",
    },
    "ravdess": {
        "owner": "uwrfkaggler",
        "slug": "ravdess-emotional-speech-audio",
        "dest_dir": RAW_DATA_DIR / "ravdess",
        "zip_name": "ravdess.zip",
    },
    "cremad": {
        "owner": "ejlok1",
        "slug": "cremad",
        "dest_dir": RAW_DATA_DIR / "cremad",
        "zip_name": "cremad.zip",
    },
}


def _check_credentials() -> None:
    token, source = get_access_token_from_env()
    if token:
        print(f"Using Kaggle token from: {source}")
        return
    kdir = Path.home() / ".kaggle"
    print("ERROR: Kaggle credentials not found.")
    print("\nSet up ONE of these:")
    print("  1. $env:KAGGLE_API_TOKEN = 'KGAT_...'")
    print(f"  2. Save token to {kdir / 'access_token'}")
    print("\nOr run: .\\scripts\\setup_kaggle.ps1")
    sys.exit(1)


def _unzip(zip_path: Path, dest: Path) -> None:
    print(f"Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)


def _count_wavs(dest: Path) -> int:
    return len(list(dest.glob("**/*.wav")))


def _fer_ready(dest: Path) -> bool:
    train_dir = dest / "train"
    return train_dir.exists() and len(list(train_dir.glob("*/*.jpg"))) > 20000


def _save_response_stream(resp, zip_path: Path) -> None:
    total = int(resp.headers.get("Content-Length", 0))
    downloaded = 0
    chunk_size = 1024 * 1024
    with zip_path.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            if not chunk:
                continue
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded * 100 // total
                print(f"\r  Downloading... {downloaded // 1_048_576} MB / {total // 1_048_576} MB ({pct}%)", end="", flush=True)
            else:
                print(f"\r  Downloading... {downloaded // 1_048_576} MB", end="", flush=True)
    print()


def download_dataset(client: KaggleClient, name: str, force: bool = False) -> None:
    info = DATASETS[name]
    dest = info["dest_dir"]
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / info["zip_name"]

    if not force:
        if name == "fer" and _fer_ready(dest):
            print(f"SKIP {name.upper()}: FER2013 already present ({dest})")
            return
        if name == "ravdess" and _count_wavs(dest) >= 1400:
            print(f"SKIP {name.upper()}: RAVDESS already present ({_count_wavs(dest)} wav files)")
            return

    print(f"\n>>> Downloading {name.upper()} ({info['owner']}/{info['slug']})...")
    print("  Requesting from Kaggle API (may take several minutes)...")
    req = ApiDownloadDatasetRequest()
    req.owner_slug = info["owner"]
    req.dataset_slug = info["slug"]

    resp = client.datasets.dataset_api_client.download_dataset(req)
    if resp.status_code != 200:
        print(f"FAILED: HTTP {resp.status_code}")
        print(resp.text[:500] if resp.text else "")
        sys.exit(1)

    _save_response_stream(resp, zip_path)
    print(f"Downloaded {zip_path.name} ({zip_path.stat().st_size / 1_048_576:.1f} MB)")

    _unzip(zip_path, dest)
    zip_path.unlink(missing_ok=True)
    print(f"Extracted to {dest}")

    if name == "fer":
        csv_files = list(dest.rglob("fer2013.csv"))
        if csv_files and csv_files[0] != dest / "fer2013.csv":
            shutil.copy2(csv_files[0], dest / "fer2013.csv")
            print(f"Copied to {dest / 'fer2013.csv'}")
    if name == "ravdess":
        print(f"  RAVDESS wav files: {_count_wavs(dest)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download datasets via Kaggle API")
    parser.add_argument(
        "--dataset",
        choices=["fer", "ravdess", "cremad", "all"],
        default="all",
        help="Which dataset to download (default: fer + ravdess)",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist")
    args = parser.parse_args()

    ensure_directories()
    _check_credentials()
    client = KaggleClient()

    if args.dataset == "all":
        for key in ("fer", "ravdess"):
            download_dataset(client, key, force=args.force)
        print("\nOptional: python scripts/download_kaggle_datasets.py --dataset cremad")
    else:
        download_dataset(client, args.dataset, force=args.force)

    print("\nNext steps:")
    print("  python scripts/prepare_datasets.py")
    print("  python scripts/train_all.py")


if __name__ == "__main__":
    main()
