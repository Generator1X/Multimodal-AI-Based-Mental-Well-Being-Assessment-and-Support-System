"""SQLite session persistence for progress tracking."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, create_engine, inspect, text
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from src.config import DATABASE_URL
from src.utils import DB_PATH, ensure_directories, new_session_id, utc_now

Base = declarative_base()


class SessionRecord(Base):
    __tablename__ = "sessions"

    id = Column(String, primary_key=True)
    created_at = Column(DateTime, nullable=False)
    duration_min = Column(Float, default=0.0)
    wellbeing_score = Column(Float, nullable=False)
    phq9_score = Column(Integer, default=0)
    gad7_score = Column(Integer, default=0)
    dass_scores = Column(Text, default="{}")
    fer_summary = Column(Text, default="{}")
    ser_summary = Column(Text, default="{}")
    nlp_summary = Column(Text, default="{}")
    conversation_log = Column(Text, default="[]")
    indicators = Column(Text, default="{}")
    recommendations = Column(Text, default="[]")
    feature_vector = Column(Text, default="[]")
    self_report_mood = Column(Float, default=5.0)
    sleep_quality = Column(Float, default=5.0)
    crisis_flag = Column(Boolean, default=False)
    crisis_level = Column(String, default="none")
    user_alias = Column(String, default="anonymous")


_engine = None
_SessionLocal = None


def get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        ensure_directories()
        url = DATABASE_URL if DATABASE_URL.startswith("sqlite") else DATABASE_URL
        if url.startswith("sqlite"):
            db_path = url.replace("sqlite:///", "")
            _engine = create_engine(f"sqlite:///{db_path}", echo=False)
        else:
            _engine = create_engine(url, echo=False)
        Base.metadata.create_all(_engine)
        _migrate_schema(_engine)
        _SessionLocal = sessionmaker(bind=_engine)
    return _engine


def _migrate_schema(engine) -> None:
    """Add new columns to existing SQLite databases."""
    insp = inspect(engine)
    if "sessions" not in insp.get_table_names():
        return
    existing = {c["name"] for c in insp.get_columns("sessions")}
    migrations = {
        "nlp_summary": "TEXT DEFAULT '{}'",
        "conversation_log": "TEXT DEFAULT '[]'",
        "crisis_flag": "BOOLEAN DEFAULT 0",
        "crisis_level": "VARCHAR DEFAULT 'none'",
        "user_alias": "VARCHAR DEFAULT 'anonymous'",
    }
    with engine.connect() as conn:
        for col, typedef in migrations.items():
            if col not in existing:
                conn.execute(text(f"ALTER TABLE sessions ADD COLUMN {col} {typedef}"))
        conn.commit()


def get_db() -> Session:
    get_engine()
    return _SessionLocal()


def _dump(data: Any) -> str:
    return json.dumps(data, default=str)


def save_session(
    wellbeing_score: float,
    phq9_score: int = 0,
    gad7_score: int = 0,
    dass_scores: dict | None = None,
    fer_summary: dict | None = None,
    ser_summary: dict | None = None,
    nlp_summary: dict | None = None,
    conversation_log: list | None = None,
    indicators: dict | None = None,
    recommendations: list | None = None,
    feature_vector: list | None = None,
    duration_min: float = 0.0,
    self_report_mood: float = 5.0,
    sleep_quality: float = 5.0,
    crisis_flag: bool = False,
    crisis_level: str = "none",
    user_alias: str = "anonymous",
    session_id: str | None = None,
) -> str:
    """Persist an assessment session and return its ID."""
    sid = session_id or new_session_id()
    record = SessionRecord(
        id=sid,
        created_at=utc_now(),
        duration_min=duration_min,
        wellbeing_score=wellbeing_score,
        phq9_score=phq9_score,
        gad7_score=gad7_score,
        dass_scores=_dump(dass_scores or {}),
        fer_summary=_dump(fer_summary or {}),
        ser_summary=_dump(ser_summary or {}),
        nlp_summary=_dump(nlp_summary or {}),
        conversation_log=_dump(conversation_log or []),
        indicators=_dump(indicators or {}),
        recommendations=_dump(recommendations or []),
        feature_vector=_dump(feature_vector or []),
        self_report_mood=self_report_mood,
        sleep_quality=sleep_quality,
        crisis_flag=crisis_flag,
        crisis_level=crisis_level,
        user_alias=user_alias,
    )
    db = get_db()
    try:
        db.add(record)
        db.commit()
    finally:
        db.close()
    return sid


def get_session(session_id: str) -> dict | None:
    db = get_db()
    try:
        row = db.query(SessionRecord).filter(SessionRecord.id == session_id).first()
        if not row:
            return None
        return _row_to_dict(row)
    finally:
        db.close()


def list_sessions(limit: int = 50) -> list[dict]:
    db = get_db()
    try:
        rows = (
            db.query(SessionRecord)
            .order_by(SessionRecord.created_at.desc())
            .limit(limit)
            .all()
        )
        return [_row_to_dict(r) for r in rows]
    finally:
        db.close()


def get_progress_data() -> list[dict]:
    """Return score history for charts."""
    sessions = list_sessions(100)
    return [
        {
            "session_id": s["id"],
            "date": s["created_at"],
            "wellbeing_score": s["wellbeing_score"],
            "phq9": s["phq9_score"],
            "gad7": s["gad7_score"],
            "crisis_flag": s.get("crisis_flag", False),
        }
        for s in reversed(sessions)
    ]


def export_sessions_csv(path: str | None = None) -> str:
    """Export all sessions to CSV. Returns file path."""
    import csv
    from src.utils import REPORTS_DIR

    sessions = list_sessions(500)
    out = path or str(REPORTS_DIR / "session_export.csv")
    if not sessions:
        return out

    keys = list(sessions[0].keys())
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for s in sessions:
            row = dict(s)
            for k in ("dass_scores", "fer_summary", "ser_summary", "nlp_summary", "indicators", "recommendations", "conversation_log", "feature_vector"):
                if k in row and isinstance(row[k], (dict, list)):
                    row[k] = json.dumps(row[k])
            writer.writerow(row)
    return out


def _row_to_dict(row: SessionRecord) -> dict:
    return {
        "id": row.id,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "duration_min": row.duration_min,
        "wellbeing_score": row.wellbeing_score,
        "phq9_score": row.phq9_score,
        "gad7_score": row.gad7_score,
        "dass_scores": json.loads(row.dass_scores or "{}"),
        "fer_summary": json.loads(row.fer_summary or "{}"),
        "ser_summary": json.loads(row.ser_summary or "{}"),
        "nlp_summary": json.loads(getattr(row, "nlp_summary", None) or "{}"),
        "conversation_log": json.loads(getattr(row, "conversation_log", None) or "[]"),
        "indicators": json.loads(row.indicators or "{}"),
        "recommendations": json.loads(row.recommendations or "[]"),
        "feature_vector": json.loads(row.feature_vector or "[]"),
        "self_report_mood": row.self_report_mood,
        "sleep_quality": row.sleep_quality,
        "crisis_flag": bool(getattr(row, "crisis_flag", False)),
        "crisis_level": getattr(row, "crisis_level", "none") or "none",
        "user_alias": getattr(row, "user_alias", "anonymous") or "anonymous",
    }
