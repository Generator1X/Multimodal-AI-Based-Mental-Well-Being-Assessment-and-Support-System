"""Shared utilities for Talk2Mind."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DOCS_DIR = BASE_DIR / "docs"
SCRIPTS_DIR = BASE_DIR / "scripts"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

FER_MODEL_PATH = MODELS_DIR / "fer_model.keras"
SER_MODEL_PATH = MODELS_DIR / "ser_model.pkl"
FUSION_MODEL_PATH = MODELS_DIR / "fusion_model.pkl"
METADATA_PATH = MODELS_DIR / "metadata.json"
DB_PATH = BASE_DIR / "talk2mind.db"

FER_EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
SER_EMOTIONS = ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]

FER_IMG_SIZE = 48
AUDIO_SAMPLE_RATE = 16000
RANDOM_SEED = 42

FEATURE_NAMES = [
    "fer_angry", "fer_disgust", "fer_fear", "fer_happy", "fer_sad", "fer_surprise", "fer_neutral",
    "ser_angry", "ser_calm", "ser_disgust", "ser_fearful", "ser_happy", "ser_neutral", "ser_sad", "ser_surprised",
    "phq9_norm", "gad7_norm", "dass_dep", "dass_anx", "dass_str",
    "self_report_mood", "sleep_quality", "session_duration_min",
    "nlp_sentiment", "nlp_distress", "nlp_anxiety", "nlp_stress", "nlp_sleep",
]

CRISIS_DISCLAIMER = (
    "If you are in crisis or having thoughts of self-harm, please call 988 (US) "
    "or your local emergency number immediately."
)

DISCLAIMER = (
    "Talk2Mind provides wellness insights only and is not a medical diagnosis. "
    "If you are in crisis or need clinical support, please contact a qualified mental health professional."
)


def ensure_directories() -> None:
    """Create required project directories."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SYNTHETIC_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        DOCS_DIR,
        SCRIPTS_DIR,
        NOTEBOOKS_DIR,
        BASE_DIR / "app",
        BASE_DIR / "tests",
        BASE_DIR / "backend",
        BASE_DIR / "backend" / "api",
    ):
        directory.mkdir(parents=True, exist_ok=True)


def save_json(data: dict, path: Path) -> None:
    """Serialize a dictionary to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=_json_default)


def load_json(path: Path) -> dict:
    """Load a JSON file if it exists."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _json_default(obj):
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def new_session_id() -> str:
    """Generate a unique session identifier."""
    return str(uuid.uuid4())


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc)
