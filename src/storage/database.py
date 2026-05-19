from __future__ import annotations

import sqlite3
from pathlib import Path

from src.config.settings import settings


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    platform TEXT,
    author_id TEXT,
    title TEXT,
    description TEXT,
    publish_time TEXT,
    duration_sec REAL,
    play_count INTEGER,
    like_count INTEGER,
    comment_count INTEGER,
    share_count INTEGER,
    favorite_count INTEGER,
    follower_count INTEGER,
    video_path TEXT
);

CREATE TABLE IF NOT EXISTS diffusion_index (
    video_id TEXT PRIMARY KEY,
    log_play_norm REAL,
    like_rate_norm REAL,
    comment_rate_norm REAL,
    share_rate_norm REAL,
    favorite_rate_norm REAL,
    diffusion_index REAL
);

CREATE TABLE IF NOT EXISTS multimodal_features (
    video_id TEXT PRIMARY KEY,
    text_features_json TEXT,
    audio_features_json TEXT,
    visual_features_json TEXT,
    cross_modal_features_json TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS reports (
    video_id TEXT PRIMARY KEY,
    single_video_report TEXT,
    mechanism_summary TEXT,
    created_at TEXT
);
"""


def initialize_database(path: str | Path | None = None) -> Path:
    database_path = Path(path) if path else settings.database_path
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        connection.executescript(SCHEMA_SQL)
    return database_path
