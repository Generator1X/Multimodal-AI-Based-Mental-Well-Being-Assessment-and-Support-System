"""Application configuration from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent

APP_NAME = os.getenv("APP_NAME", "Talk2Mind")
APP_ENV = os.getenv("APP_ENV", "development")
DEBUG = os.getenv("DEBUG", "true").lower() == "true"

# Database (SQLite default — matches existing stack)
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'talk2mind.db').as_posix()}")

# Optional OpenAI for enhanced conversation (falls back to rule-based)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
USE_LLM = bool(OPENAI_API_KEY)

# Crisis hotlines (configurable by region)
CRISIS_HOTLINE = os.getenv("CRISIS_HOTLINE", "988")
CRISIS_HOTLINE_LABEL = os.getenv("CRISIS_HOTLINE_LABEL", "Suicide & Crisis Lifeline (US): 988")
CRISIS_TEXT_LINE = os.getenv("CRISIS_TEXT_LINE", "Text HOME to 741741")

# API
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
